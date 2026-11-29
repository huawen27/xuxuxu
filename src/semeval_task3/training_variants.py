"""Optional EMA state and layer-wise optimizer groups for LoRA training."""

from contextlib import contextmanager


class TrainableEMA:
    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError('EMA decay must be between 0 and 1 (exclusive)')
        self.decay = decay
        self.parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        self.shadow = {name: p.detach().float().clone() for name, p in self.parameters.items()}

    def update(self):
        for name, shadow in self.shadow.items():
            shadow.lerp_(self.parameters[name].detach().float(), 1 - self.decay)

    def state_dict(self):
        return {name: tensor.cpu() for name, tensor in self.shadow.items()}

    def load_state_dict(self, state):
        if self.shadow.keys() != state.keys() or any(t.shape != state[n].shape for n, t in self.shadow.items()):
            raise ValueError('EMA checkpoint parameters do not match the model')
        for name, tensor in self.shadow.items():
            tensor.copy_(state[name])

    def copy_to_model(self):
        for name, parameter in self.parameters.items():
            parameter.detach().copy_(self.shadow[name])

    @contextmanager
    def evaluation_weights(self):
        live = {name: parameter.detach().clone() for name, parameter in self.parameters.items()}
        try:
            self.copy_to_model()
            yield
        finally:
            for name, parameter in self.parameters.items():
                parameter.detach().copy_(live[name])


def xlmr_llrd_groups(model, learning_rate, decay):
    if not 0 < decay <= 1:
        raise ValueError('LLRD decay must be greater than 0 and at most 1')
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    layers = list(base.roberta.encoder.layer)
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assigned = set()
    groups = []
    exponents = [*range(len(layers) - 1, -1, -1), 0]
    for module, exponent in zip([*layers, base.classifier], exponents, strict=True):
        params = [p for p in module.parameters() if p.requires_grad]
        if params:
            ids = {id(p) for p in params}
            if ids & assigned:
                raise ValueError('A trainable XLM-R parameter belongs to multiple LLRD groups')
            assigned.update(ids)
            groups.append({'params': params, 'lr': learning_rate * decay ** exponent})
    if assigned != trainable or not groups:
        raise ValueError('Cannot assign all trainable XLM-R parameters to encoder layers and the classifier')
    return groups
