"""Multimodal teacher update: supervised forecasts with available solar observations."""
import jax
import jax.numpy as jnp
import optax
from training_utils import competition_loss, speed_to_kms


def make_train_step(cfg, teacher=None, teacher_params=None):
    @jax.jit
    def step(state, inputs, target_kms, valid, available, key):
        def loss_fn(params):
            out = state.apply_fn({'params': params}, **inputs, solar_keep=available,
                                 deterministic=False, rngs={'dropout': key})
            score, _ = competition_loss(speed_to_kms(out['speed_z']), target_kms, valid)
            loss = score / cfg.loss_scale_kms + cfg.alignment_weight * out['alignment_loss']
            return loss, {'score_kms': score, 'alignment': out['alignment_loss']}
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(grads=grads), {**metrics, 'loss': loss,
            'grad_norm': optax.global_norm(grads)}
    return step
