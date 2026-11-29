"""Position-based target views, token budgets, and frozen target-aware encoders."""
import gc
import numpy as np
from .runtime import ArrayCache, fingerprint, require_colab_gpu

VIEW_VERSION = 'original-char-span-tags-native-pair-v2'


def special_ids(tokenizer,*sequences):
    """Build special-token-wrapped IDs, tolerating tokenizers without the helper."""
    try:
        return tokenizer.build_inputs_with_special_tokens(*sequences)
    except AttributeError:
        if len(sequences) == 1:
            return [tokenizer.cls_token_id, *sequences[0], tokenizer.sep_token_id]
        first, second = sequences
        return [tokenizer.cls_token_id, *first, tokenizer.sep_token_id,
                tokenizer.sep_token_id, *second, tokenizer.sep_token_id]


def lexeme_inputs(row,tokenizer,max_length=128):
    """WordTransformer's separate left/tag/target/tag/right tokenization."""
    text,start,end=row['text'],int(row['start']),int(row['end'])
    if not 0<=start<end<=len(text): raise ValueError('Invalid target span')
    encode=lambda s:tokenizer.encode(s,add_special_tokens=False)
    left,right=encode(text[:start]),encode(text[end:])
    middle=encode('<t>')+encode(text[start:end])+encode('</t>')
    available=max_length-tokenizer.num_special_tokens_to_add(pair=False)-len(middle)
    if available<0: raise ValueError('Lexeme target cannot fit')
    take_left=min(len(left),available//2)
    take_right=min(len(right),available-take_left)
    take_left=min(len(left),available-take_right)
    ids=special_ids(tokenizer,(left[-take_left:] if take_left else [])+middle+right[:take_right])
    return {'input_ids':ids,'attention_mask':[1]*len(ids)}


def target_window(row,tokenizer,max_tokens):
    text,start,end = row['text'],int(row['start']),int(row['end'])
    if not 0<=start<end<=len(text): raise ValueError('Invalid target span')
    def view(radius):
        return text[max(0,start-radius):start]+'<t>'+text[start:end]+'</t>'+text[end:min(len(text),end+radius)]
    def fits(s): return len(tokenizer.encode(s,add_special_tokens=False))<=max_tokens
    if not fits(view(0)): raise ValueError('Target plus markers cannot fit token budget')
    lo,hi = 0,len(text)
    while lo<hi:
        mid = (lo+hi+1)//2
        if fits(view(mid)): lo=mid
        else: hi=mid-1
    return view(lo)


def mask_target(row, mask_token):
    """Replace the annotated occurrence in a copy; offsets stay character based."""
    text, start, end = row['text'], int(row['start']), int(row['end'])
    if not mask_token or not 0 <= start < end <= len(text):
        raise ValueError('Mask token and valid target span are required')
    return {**row, 'text': text[:start]+mask_token+text[end:],
            'start': start, 'end': start+len(mask_token)}


def pair_inputs(row,second,tokenizer,max_length=256,definition_limit=96,definition_first=False):
    budget = max_length-tokenizer.num_special_tokens_to_add(pair=True)
    if isinstance(second,dict):
        first_budget = budget//2
        first_text = target_window(row,tokenizer,first_budget)
        first = tokenizer.encode(first_text,add_special_tokens=False)
        second_text = target_window(second,tokenizer,budget-len(first))
        other = tokenizer.encode(second_text,add_special_tokens=False)
    else:
        minimum = len(tokenizer.encode('<t>'+row['text'][row['start']:row['end']]+'</t>',add_special_tokens=False))
        second_text = second
        other = tokenizer.encode(second,add_special_tokens=False)[:min(definition_limit,budget-minimum)]
        if not other: raise ValueError('Definition cannot fit token budget')
        first_text = target_window(row,tokenizer,budget-len(other))
        first = tokenizer.encode(first_text,add_special_tokens=False)
    if definition_first and isinstance(second, str):
        first, other = other, first
        first_text, second_text = second_text, first_text
    if getattr(tokenizer, 'is_fast', False):
        # Generic fast tokenizers keep their special-token template in the backend.
        # Their Python build_inputs_with_special_tokens may only concatenate IDs.
        backend = tokenizer.backend_tokenizer
        first_encoding = backend.encode(first_text, add_special_tokens=False)
        second_encoding = backend.encode(second_text, add_special_tokens=False)
        first_encoding.truncate(len(first))
        second_encoding.truncate(len(other))
        encoding = backend.post_process(first_encoding, second_encoding, add_special_tokens=True)
        result = {'input_ids': encoding.ids, 'attention_mask': encoding.attention_mask}
        if 'token_type_ids' in tokenizer.model_input_names:
            result['token_type_ids'] = encoding.type_ids
    else:
        ids = special_ids(tokenizer,first,other)
        result = {'input_ids':ids,'attention_mask':[1]*len(ids)}
        if 'token_type_ids' in tokenizer.model_input_names:
            result['token_type_ids'] = tokenizer.create_token_type_ids_from_sequences(first,other)
    if len(result['input_ids'])>max_length: raise ValueError('Token budget overflow')
    if any(len(values) != len(result['input_ids']) for values in result.values()):
        raise ValueError('Pair token IDs, attention mask and segment IDs must have equal lengths')
    return result


def pin_model(model,lock):
    """Resolve main once in Colab and persist immutable HF commit IDs."""
    from huggingface_hub import HfApi
    name,requested = model['name'],model.get('revision','main')
    ident = name+'@'+requested
    if ident not in lock:
        lock[ident] = HfApi().model_info(name,revision=requested).sha
    return {**model,'revision':lock[ident]}


def frozen_embeddings(rows,model_spec,cache_dir,max_length=128,batch_size=16):
    require_colab_gpu()
    from sentence_transformers import SentenceTransformer
    import torch
    from .runtime import environment
    identity = {'rows':rows,'model':model_spec,'max_length':max_length,'view':VIEW_VERSION,'backend':'segmented-lexeme-tagged-durel-published-pooling-v2',
                'packages':environment()['packages']}
    cache = ArrayCache(cache_dir)
    cached = cache.get(identity)
    if cached is not None: return cached
    model = SentenceTransformer(model_spec['name'],revision=model_spec['revision'],device='cuda',trust_remote_code=False)
    model.max_seq_length = max_length
    is_lexeme = model_spec['name']=='pierluigic/xl-lexeme'
    features = [lexeme_inputs(r,model.tokenizer,max_length) for r in rows] if is_lexeme else None
    texts = None if is_lexeme else [target_window(r,model.tokenizer,max_length-model.tokenizer.num_special_tokens_to_add(pair=False)) for r in rows]
    try:
        for attempt in range(4):
            try:
                if is_lexeme:
                    output=[]; model.eval()
                    with torch.inference_mode():
                        for start in range(0,len(features),batch_size):
                            batch=model.tokenizer.pad(features[start:start+batch_size],padding=True,return_tensors='pt')
                            result=model({k:v.to('cuda') for k,v in batch.items()})['sentence_embedding']
                            output.append(torch.nn.functional.normalize(result,dim=1).float().cpu().numpy())
                    vectors=np.concatenate(output)
                else:
                    vectors = model.encode(texts,batch_size=batch_size,show_progress_bar=True,convert_to_numpy=True,normalize_embeddings=True)
                cache.put(identity,vectors)
                return vectors
            except torch.cuda.OutOfMemoryError:
                if attempt==3 or batch_size==1: raise RuntimeError('Frozen encoder OOM after bounded retries; reduce max_length or use a larger Colab GPU') from None
                batch_size = max(1,batch_size//2); gc.collect(); torch.cuda.empty_cache()
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()
