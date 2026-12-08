"""Project 4: Flow Matching Sampling

含 TODO 17 (Euler ODE sampler) 和 TODO 18 (CFG for FM)
"""
import argparse
import os

import torch
import torchvision
import yaml

from train import build_model


@torch.no_grad()
def euler_sample(model, n_samples, n_steps, num_classes, class_label, image_size=32, device='cuda'):
    """
    TODO 17: Implement Euler ODE sampler
    """
    # 1. Inicializar x con ruido puro (x_0)
    x = torch.randn(n_samples, 3, image_size, image_size, device=device)
    
    # 2. Crear las etiquetas de clase
    y = torch.full((n_samples,), class_label, dtype=torch.long, device=device)
    
    # 3. Crear los pasos de tiempo de 0 a 1
    timesteps = torch.linspace(0, 1, n_steps + 1, device=device)
    
    # 4. Bucle de integración Euler
    for i in range(n_steps):
        t = timesteps[i]
        dt = timesteps[i+1] - timesteps[i]
        
        # El modelo espera t como un tensor (B,)
        t_batch = t.repeat(n_samples)
        v = model(x, t_batch, y)
        
        # Actualizar x (nota el + en lugar del - de DDPM)
        x = x + v * dt
        
    # 5. Retornar y hacer clamp
    return x.clamp(-1, 1)


@torch.no_grad()
def euler_sample_cfg(model, n_samples, n_steps, num_classes, class_label, cfg_scale,
                     image_size=32, device='cuda'):
    """
    TODO 18: Implement CFG for Flow Matching
    """
    x = torch.randn(n_samples, 3, image_size, image_size, device=device)
    y_cond = torch.full((n_samples,), class_label, dtype=torch.long, device=device)
    y_null = torch.full((n_samples,), num_classes, dtype=torch.long, device=device)
    
    timesteps = torch.linspace(0, 1, n_steps + 1, device=device)
    
    for i in range(n_steps):
        t = timesteps[i]
        dt = timesteps[i+1] - timesteps[i]
        
        # Optimización: concatenar para hacer un solo forward pass (batch de 2*n)
        x_in = torch.cat([x, x], dim=0)
        y_in = torch.cat([y_null, y_cond], dim=0)
        t_batch = t.repeat(2 * n_samples)
        
        v_out = model(x_in, t_batch, y_in)
        v_uncond, v_cond = v_out.chunk(2)
        
        # CFG linear combination
        v = v_uncond + cfg_scale * (v_cond - v_uncond)
        
        x = x + v * dt
        
    return x.clamp(-1, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to checkpoint')
    parser.add_argument('--output', default='samples/')
    parser.add_argument('--nfe', type=int, nargs='+', default=[4, 8, 16, 32, 50])
    parser.add_argument('--cfg', type=float, nargs='+', default=[0.0, 1.0, 3.0, 7.5])
    parser.add_argument('--n_samples', type=int, default=64)
    parser.add_argument('--class_label', type=int, default=0)
    parser.add_argument('--use_ema', action='store_true', default=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.model, map_location=device)
    cfg = ckpt['cfg']
    model = build_model(cfg).to(device)

    state = ckpt['ema'] if (args.use_ema and 'ema' in ckpt) else ckpt['model']
    model.load_state_dict(state)
    model.eval()
    num_classes = cfg['model']['num_classes']

    os.makedirs(args.output, exist_ok=True)

    for nfe in args.nfe:
        for cfg_scale in args.cfg:
            print(f"Sampling NFE={nfe}, CFG={cfg_scale}...")
            if cfg_scale == 0.0:
                # Unconditional (no CFG)
                samples = euler_sample(model, args.n_samples, nfe,
                                       num_classes, args.class_label, device=device)
            else:
                samples = euler_sample_cfg(model, args.n_samples, nfe,
                                           num_classes, args.class_label, cfg_scale, device=device)

            samples = ((samples.clamp(-1, 1) + 1) / 2).cpu()
            grid = torchvision.utils.make_grid(samples, nrow=8)
            fp = os.path.join(args.output, f'nfe{nfe}_cfg{cfg_scale}_class{args.class_label}.png')
            torchvision.utils.save_image(grid, fp)
            print(f"  Saved to {fp}")


if __name__ == '__main__':
    main()