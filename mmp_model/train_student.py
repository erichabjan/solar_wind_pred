"""ACE-only student update with a frozen multimodal teacher for supervision."""
import jax
import jax.numpy as jnp
import optax
from training_utils import competition_loss, speed_to_kms


def make_train_step(cfg, teacher, teacher_params):
    if teacher is None or teacher_params is None:
        raise ValueError('Student distillation requires a frozen teacher checkpoint')

    @jax.jit
    def step(state, inputs, target_kms, valid, available, key):
        teacher_out = teacher.apply({'params': teacher_params}, **inputs,
                                    solar_keep=available, return_aux=True)
        teacher_out = jax.tree_util.tree_map(jax.lax.stop_gradient, teacher_out)
        student_inputs = {k: inputs[k] for k in ('ace', 'issue', 'target_geometry')}
        def loss_fn(params):
            student = state.apply_fn({'params': params}, **student_inputs, return_aux=True,
                                     deterministic=False, rngs={'dropout': key})
            score, _ = competition_loss(speed_to_kms(student['speed_z']), target_kms, valid)
            # Forecast guidance is meaningful only where the teacher has solar context.
            paired = available.any(-1)[:, None] & valid
            output_loss = jnp.sum(jnp.where(paired,
                (student['speed_z'] - teacher_out['speed_z']) ** 2, 0.)) / jnp.maximum(paired.sum(), 1)
            terms = []
            for kind, slots in teacher_out['teacher_slots'].items():
                mask = teacher_out['support_masks'][kind]
                error = jnp.mean((student['projected_slots'][kind] - slots) ** 2, -1)
                terms.append(jnp.sum(jnp.where(mask, error, 0.)) / jnp.maximum(mask.sum(), 1))
            alignment = sum(terms) / max(len(terms), 1)
            loss = score / cfg.loss_scale_kms + cfg.output_weight * output_loss + cfg.alignment_weight * alignment
            return loss, {'score_kms': score, 'alignment': alignment, 'output_distillation': output_loss}
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(grads=grads), {**metrics, 'loss': loss,
            'grad_norm': optax.global_norm(grads)}
    return step
