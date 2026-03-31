import jax
import jax.numpy as jnp

print("--- Verificação de Hardware ---")
devices = jax.devices()
print(f"Dispositivos: {devices}")

if 'GpuDevice' in str(devices[0]):
    print("✅ SUCESSO! A tua A40 foi detetada.")
    # Teste de velocidade
    x = jnp.ones((1000, 1000))
    y = x @ x
    print("Teste de matriz concluído na GPU.")
else:
    print("❌ FALHA: Continua no CPU. Verifica se o driver NVIDIA está bem carregado.")