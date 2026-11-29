import unittest

import numpy as np

from semeval_task3.training import CrossEncoder


class Tensor(np.ndarray):
    def detach(self):
        return self

    def cpu(self):
        return self

    def clone(self):
        return self.copy()

    def copy_(self, source):
        self[:] = source


class EncoderFixture:
    def __init__(self):
        self.tensors = {
            'embedding': np.array([[1., 2.], [3., 4.], [5., 6.]]).view(Tensor),
            'backbone': np.array([7.]).view(Tensor),
            'lora': np.array([8.]).view(Tensor),
            'head': np.array([9.]).view(Tensor),
            'running': np.array([10.]).view(Tensor),
        }
        self.embedding = type('Embedding', (), {'weight': self.tensors['embedding']})()

    def state_dict(self):
        return dict(self.tensors)

    def named_parameters(self):
        for name, value in self.tensors.items():
            if name != 'running':
                value.requires_grad = name in {'lora', 'head'}
                yield name, value

    def named_buffers(self):
        yield 'running', self.tensors['running']

    def get_input_embeddings(self):
        return self.embedding

    def load_state_dict(self, state, strict=True):
        if strict and self.tensors.keys() != state.keys():
            raise ValueError('incomplete full state')
        for name, value in state.items():
            self.tensors[name].copy_(value)


def encoder(lora):
    result = CrossEncoder.__new__(CrossEncoder)
    result.config = {'lora': lora}
    result.model = EncoderFixture()
    result.base_vocab_size = 2
    return result


class LoraCheckpointTests(unittest.TestCase):
    def test_compact_state_restores_head_adapter_and_added_token(self):
        source = encoder(True)
        state = source._model_state()
        self.assertEqual(set(state['tensors']), {'lora', 'head', 'running'})
        self.assertEqual(state['embedding_tail'].shape, (1, 2))
        self.assertFalse(np.shares_memory(state['embedding_tail'], source.model.tensors['embedding']))

        target = encoder(True)
        target.model.tensors['embedding'][2:] = 0
        for name in ('lora', 'head', 'running'):
            target.model.tensors[name][:] = 0
        target._load_model_state(state)
        for name, expected in source.model.tensors.items():
            np.testing.assert_array_equal(target.model.tensors[name], expected)

        del state['tensors']['head']
        with self.assertRaises(ValueError):
            target._load_model_state(state)

    def test_full_training_and_legacy_lora_keep_full_state_support(self):
        full = encoder(False)._model_state()
        self.assertIn('backbone', full)
        target = encoder(True)
        target.model.tensors['head'][:] = 0
        target._load_model_state(full)
        np.testing.assert_array_equal(target.model.tensors['head'], [9.])
        with self.assertRaises(ValueError):
            encoder(False)._load_model_state(encoder(True)._model_state())
