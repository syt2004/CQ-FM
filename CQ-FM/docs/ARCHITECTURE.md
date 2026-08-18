# CQ-FM retained architecture

## Stage 1: consequence geometry

The frozen encoder predicts task-relevant future consequences from the
deployable observation and an action chunk:

```text
E_phi(o_t, l, A_t:t+H) -> consequence trajectory [B, H, D_effect]
```

Environment state is used only as a training target. It is not an inference
input.

## Stage 2: consequence-quotient flow matching

For flow error

```text
e_theta = v_theta(A_t, o, l, t) - (epsilon - A),
```

CQ-FM computes the matrix-free Jacobian-vector product

```text
J_E e_theta = D_A E_phi(o, A_t) e_theta
L_CQ = ||J_E e_theta||^2 / stopgrad(||e_theta||^2 + eps)
L = L_FM + lambda_CQ L_CQ.
```

Only the action expert and action projections are adapted. Vision/VLM and the
state projection remain frozen. The retained checkpoint uses the trust-region
weight interpolation

```text
theta_CQ = theta_SmolVLA + 0.25 (theta_adapted - theta_SmolVLA).
```

This preserves the released policy prior while retaining the learned CQ
direction.

## Stage 3: consequence-geometric closed loop

Given base chunk `A0`, target predictor `g_psi`, temporal difference matrix
`D`, and consequence residual `r`, each accepted local update solves

```text
M = J^T W J + beta I + gamma D^T D + delta I
b = J^T W r + beta(A-A0) + gamma D^T D A
A_next = Project_U(A - eta M^-1 b).
```

`Jv`/`J^T u` are evaluated with autograd and the linear system is solved by
conjugate gradients; no dense Jacobian is formed. Confidence, OOD,
linearization-error, objective-decrease, and trust-region gates may reject a
correction. Only the first five actions are executed before replanning.

## Runtime tensor path

```text
RGB + state + language
        -> SmolVLA action chunk A0 [B, 50, 4]
        -> Stage-1 E_phi and Stage-3 g_psi
        -> projected correction A* [B, 50, 4]
        -> execute A*[0:5]
        -> new observation and replan
```

The official baseline uses the identical environment and preprocessing with
`cq_enabled=false` and `stage3_enabled=false`.
