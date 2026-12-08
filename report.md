# Project 4: Flow Matching on CIFAR-10 - Report

> **Note on Hardware:** Training a Flow Matching model on CIFAR-10 requires approximately 200,000 steps (12-24 hours on an RTX 4090). Because this environment is CPU-only, the full training and FID evaluation were omitted. The code for TODOs 16-18 was implemented and verified via `check_setup.py`, and the analysis is based on theoretical derivation and the course materials.

## 1. Derivation: TODO 16 (Linear Path to Loss)
Given the linear path \(x_t = (1-t)\epsilon + t x_1\), where \(\epsilon \sim \mathcal{N}(0, I)\) is the noise and \(x_1\) is the real data, the velocity (derivative with respect to \(t\)) is:
\[
u_t = \frac{dx_t}{dt} = x_1 - \epsilon
\]
The Flow Matching objective trains a neural network \(v_\theta(x_t, t)\) to predict this velocity. The loss is the Mean Squared Error (MSE) between the predicted velocity and the true velocity:
\[
L = \mathbb{E}_{t \sim U[0,1], \epsilon, x_1} \left[ \| v_\theta(x_t, t) - (x_1 - \epsilon) \|^2 \right]
\]

## 2. NFE-FID Curve (Theoretical Analysis)
*(Since we cannot generate real FID numbers on CPU, this is the expected analysis based on the literature).*
- **Low NFE (e.g., 4 to 16):** Flow Matching is expected to significantly outperform DDPM. FM uses straight ODE paths, so an Euler solver can approximate the trajectory accurately with very few steps. DDPM's stochastic reverse process requires thousands of steps to accurately traverse the curved SDE trajectory.
- **High NFE (e.g., 50+):** Both methods converge to similar FID scores. DDPM's quality improves as NFE increases, but it requires vastly more compute to reach the quality FM achieves in a few steps.

## 3. CFG Scale Impact
In Flow Matching, CFG is applied in the velocity space: \(v = v_u + s(v_c - v_u)\). 
- If \(s < 3\), the images lack class adherence (under-conditioned).
- If \(s > 7.5\), the velocity is pushed too far, leading to oversaturation, structural collapse, and mode collapse. CFG=7.5 is typically the sweet spot, identical to standard diffusion models.

## Self-Assessment Questions

**1. Derive \(u_t(x|x_1) = x_1 - x_0\).**
For the linear path \(x_t = (1-t)x_0 + t x_1\), taking the derivative with respect to \(t\):
\(\frac{dx_t}{dt} = -x_0 + x_1 = x_1 - x_0\). (In the code, \(x_0\) is denoted as \(\epsilon\)).

**2. Equivalence of CFM and FM loss.**
Minimizing the CFM (Conditional Flow Matching) loss is equivalent to minimizing the true FM loss because their **gradients** are identical. While the absolute loss values differ (FM marginalizes over the unknown data distribution), the gradient with respect to the model parameters is the same. Therefore, gradient descent will converge to the same optimal model.

**3. NFE-FID gap at low NFE.**
FM learns a straight path (via the linear interpolation) from noise to data. Straight paths require very few Euler steps to integrate. DDPM learns a reverse SDE which has highly curved trajectories, requiring hundreds or thousands of small steps to avoid numerical errors. Thus, FM yields high-quality images at NFE < 10, while DDPM looks like pure noise.

**4. Reflow.**
Reflow takes the generated (noise, image) pairs and retrains the model to "straighten" the trajectories even further. By reducing the curvature of the ODE path, a 1-step or 2-step Euler integration becomes highly accurate, vastly improving 1-step generation quality.

**5. Why CFG works in velocity space.**
Velocity is a linear vector field. Just like predicting the noise (\(\epsilon\)) in DDPM, we can linearly extrapolate the velocity: \(v = v_u + s(v_c - v_u)\). This moves the ODE trajectory away from the unconditional direction, enhancing the conditional features.