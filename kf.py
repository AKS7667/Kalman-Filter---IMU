"""
Kalman Filter + LQR controller on a 1D cart.

SCENARIO
--------
A cart of mass m slides on a 1D track with light viscous damping.
We can push it with force u (our control input). A noisy position
sensor reports where it is. Our goal: drive the cart from x=5 to x=0
and hold it there, using only the noisy sensor readings.

Two things are happening in parallel at every timestep:
  1. KALMAN FILTER: fuses the noisy measurement with our physics model
     to produce a best-guess state estimate (position + velocity).
     We never measure velocity directly — the KF infers it.
  2. LQR CONTROLLER: takes that state estimate and computes the
     optimal force u to apply, minimizing a cost function that
     penalizes both "being far from target" and "using lots of force".

This is the classic "separation principle" architecture in controls:
estimator + controller, designed independently, composed together.

Prereqs: you're comfortable with Gaussians (mean + covariance) and
have seen the scalar KF in Labbe ch.1-3. This is the multivariate
version from ch.4 plus an LQR on top.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are


# ============================================================
# 1. SYSTEM DYNAMICS (the "truth" — what the cart actually does)
# ============================================================
#
# Continuous-time physics: m*x'' = u - b*x'
#   x     = position
#   x'    = velocity
#   x''   = acceleration
#   u     = applied force (our control)
#   b     = damping coefficient (friction-like drag)
#
# We discretize with timestep dt using a simple Euler integration.
# State vector: x_vec = [position, velocity]^T  (a 2x1 column).
#
# Discrete-time state-space form:
#     x_{k+1} = F @ x_k + B @ u_k + process_noise
#
# where F and B come from discretizing the physics:
#
#     position_new = position + velocity * dt
#     velocity_new = velocity + (u/m - b*velocity/m) * dt
#                  = velocity*(1 - b*dt/m) + (dt/m)*u
#
# Writing that as matrices:
#
#     F = [[1,    dt     ],      B = [[   0    ],
#          [0, 1 - b*dt/m]]           [ dt / m ]]
#
# F tells you how the state evolves on its own (no control input).
# B tells you how a control input u pushes the state.

m = 1.0      # cart mass (kg) — arbitrary but realistic for a lab cart
b = 0.2      # damping (N·s/m) — small; cart coasts a while if unpushed
dt = 0.05    # timestep (s) — 20 Hz control loop, typical for robotics

F = np.array([[1.0, dt            ],
              [0.0, 1.0 - b*dt/m ]])

B = np.array([[0.0    ],
              [dt / m ]])

# Measurement model: we only see position, not velocity.
# y_k = H @ x_k + measurement_noise
# H picks the first element of the state:
H = np.array([[1.0, 0.0]])


# ============================================================
# 2. NOISE MODELS
# ============================================================
#
# Two independent noise sources, both modeled as zero-mean Gaussians:
#
# PROCESS NOISE (Q): accounts for physics we didn't model —
#   unmodeled bumps, wind gusts, imperfect friction model, etc.
#   Larger Q = "trust the model less". If Q is too small the KF
#   will ignore real disturbances; too large and it becomes jumpy.
#
#   We put most of the noise on the VELOCITY component, because
#   unmodeled forces affect acceleration (and thus velocity) first.
#   Position only drifts as a consequence of velocity being wrong.
#
# MEASUREMENT NOISE (R): the sensor's variance. If your encoder
#   has a std dev of 0.1 m, then R = 0.1^2 = 0.01. This is usually
#   something you can measure empirically by leaving the sensor
#   still and looking at the spread of its readings.

Q = np.array([[1e-4, 0    ],     # tiny position process noise
              [0,    1e-2]])     # bigger velocity process noise

R = np.array([[0.05]])           # sensor variance: std ≈ 0.22 m — noisy!

# Square roots (std devs), used to draw samples from the true process
# and the true sensor during simulation.
process_noise_std = np.array([np.sqrt(Q[0,0]), np.sqrt(Q[1,1])])
sensor_noise_std = np.sqrt(R[0,0])


# ============================================================
# 3. LQR CONTROLLER DESIGN
# ============================================================
#
# LQR = Linear Quadratic Regulator. Given linear dynamics
# x_{k+1} = F x_k + B u_k, it finds the state-feedback gain K_lqr
# that minimizes the infinite-horizon cost:
#
#     J = sum over all k of:  x_k^T Q_lqr x_k  +  u_k^T R_lqr u_k
#
# Interpretation:
#   Q_lqr penalizes "being in a bad state" (far from origin).
#   R_lqr penalizes "using lots of control effort".
#
# The ratio Q_lqr / R_lqr is the only thing that really matters —
# it sets how aggressive the controller is. Big Q / small R = slam
# the cart to the target fast (uses lots of force). Small Q / big R =
# gentle, slow, energy-efficient response.
#
# The optimal control law turns out to be a simple linear feedback:
#     u_k = -K_lqr @ x_k
#
# where K_lqr is computed by solving the discrete algebraic Riccati
# equation (DARE). We don't derive it here — scipy does it.
#
# Note: we use the SAME Q_lqr/R_lqr names as the book/controls
# literature, but they are UNRELATED to the Kalman Q and R above.
# Naming collision is historical and unfortunate. Keep them straight:
#   Q, R           -> Kalman noise covariances (uncertainty)
#   Q_lqr, R_lqr   -> LQR cost weights (preferences)

Q_lqr = np.array([[10.0, 0.0],    # care a lot about position error
                  [0.0,  1.0]])   # care less about velocity
R_lqr = np.array([[0.1]])         # control is cheap — allow strong pushes

# Solve the Riccati equation for the optimal cost-to-go matrix P_lqr,
# then compute the feedback gain K_lqr from it.
P_lqr = solve_discrete_are(F, B, Q_lqr, R_lqr)
K_lqr = np.linalg.inv(R_lqr + B.T @ P_lqr @ B) @ (B.T @ P_lqr @ F)
# K_lqr ends up being a 1x2 row vector: [gain_on_position, gain_on_velocity].
# So u = -K_lqr @ x_estimate is a scalar force.


# ============================================================
# 4. SIMULATION SETUP
# ============================================================

T = 10.0                         # total sim time (s)
N = int(T / dt)                  # number of timesteps
t = np.arange(N) * dt            # time axis for plotting

# TRUE state of the cart — what physics is actually doing. The KF
# never sees this; it's only here so we can measure error and plot.
x_true = np.array([[5.0],        # start 5 m from target
                   [0.0]])       # at rest

# KALMAN FILTER STATE
# x_hat: our current best estimate of [position, velocity].
# We initialize it deliberately WRONG to show the filter converging.
x_hat = np.array([[4.0],         # filter thinks we're at 4, truly at 5
                  [0.0]])

# P: covariance of our estimate. Diagonal entries are the variance
# of each state; larger = "I have no idea". Starting big is a fine
# default — the filter will shrink it as measurements come in.
P = np.eye(2) * 1.0

# Storage for plotting
true_history   = np.zeros((N, 2))
est_history    = np.zeros((N, 2))
meas_history   = np.zeros(N)
control_history = np.zeros(N)
P_history      = np.zeros((N, 2))   # diagonal of P over time


# ============================================================
# 5. MAIN LOOP
# ============================================================
#
# Each iteration does four things in order:
#   (a) Controller decides u from current estimate x_hat.
#   (b) True cart takes a step under (u + process noise).
#   (c) Sensor reports position (+ noise).
#   (d) Kalman filter runs predict + update using u and the measurement.
#
# Note the order: we apply u based on the PREVIOUS estimate, then
# the filter refines using the new measurement. This matches how a
# real control loop works — you always act on stale data and then
# catch up.

for k in range(N):

    # (a) LQR control law: u = -K_lqr @ x_hat
    u = -K_lqr @ x_hat        # shape (1,1)
    u_scalar = u[0, 0]

    # (b) Advance the true cart by one timestep.
    # We use the same F,B as the filter (no model mismatch here,
    # though in real life there would be some). We also inject
    # random process noise to simulate unmodeled disturbances.
    w = np.random.randn(2, 1) * process_noise_std.reshape(2, 1)
    x_true = F @ x_true + B * u_scalar + w

    # (c) Take a noisy measurement of position.
    v = np.random.randn() * sensor_noise_std
    z = H @ x_true + v        # shape (1,1)

    # --------------------------------------------------------
    # (d) KALMAN FILTER — the whole point of the exercise
    # --------------------------------------------------------
    #
    # PREDICT step: use the model to guess where we'll be next,
    # and inflate our uncertainty because the model isn't perfect.
    #
    #     x_hat_pred = F @ x_hat + B @ u
    #     P_pred     = F @ P @ F^T + Q
    #
    # Intuition: propagating a Gaussian through a linear function
    # gives another Gaussian. The mean is pushed through F (+Bu),
    # the covariance is squeezed/stretched by F on both sides, and
    # we add Q to represent "the model got a bit worse over dt".

    x_hat = F @ x_hat + B * u_scalar
    P = F @ P @ F.T + Q

    # UPDATE step: fuse the prediction with the fresh measurement.
    #
    #     y = z - H @ x_hat_pred       <- innovation (surprise)
    #     S = H @ P_pred @ H^T + R     <- innovation covariance
    #     K = P_pred @ H^T @ S^-1       <- Kalman gain
    #     x_hat_new = x_hat_pred + K @ y
    #     P_new     = (I - K @ H) @ P_pred
    #
    # Intuition for the Kalman gain K:
    #   K is a ratio of "how uncertain I am" to "how uncertain the
    #   sensor is". If P is huge and R is tiny, K ≈ 1: trust the
    #   sensor completely, snap to it. If P is tiny and R is huge,
    #   K ≈ 0: ignore the sensor, trust the model.
    #   It's an automatic, optimal blend — recomputed every step.
    #
    #   And importantly, even though we only measure position,
    #   K has a nonzero entry for velocity. That's because the
    #   filter knows position and velocity are CORRELATED through
    #   the dynamics, so observing position tells it something
    #   about velocity too. This is how we get velocity "for free".

    y = z - H @ x_hat                   # innovation
    S = H @ P @ H.T + R                 # innovation covariance
    K = P @ H.T @ np.linalg.inv(S)      # Kalman gain, shape (2,1)
    x_hat = x_hat + K @ y
    P = (np.eye(2) - K @ H) @ P

    # Log everything for plotting
    true_history[k]    = x_true.flatten()
    est_history[k]     = x_hat.flatten()
    meas_history[k]    = z[0, 0]
    control_history[k] = u_scalar
    P_history[k]       = np.diag(P)


# ============================================================
# 6. PLOTS
# ============================================================

fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

# Position: truth vs noisy measurement vs KF estimate
axes[0].plot(t, true_history[:, 0], label='true position', linewidth=2)
axes[0].scatter(t, meas_history, s=8, alpha=0.4, label='noisy measurement')
axes[0].plot(t, est_history[:, 0], label='KF estimate', linewidth=1.5)
axes[0].axhline(0, linestyle='--', linewidth=0.8)
axes[0].set_ylabel('position (m)')
axes[0].legend(loc='upper right')
axes[0].set_title('Cart position: LQR driving to 0, KF estimating from noisy sensor')

# Velocity: truth vs KF estimate (no measurement — we never see velocity)
axes[1].plot(t, true_history[:, 1], label='true velocity', linewidth=2)
axes[1].plot(t, est_history[:, 1], label='KF estimate', linewidth=1.5)
axes[1].axhline(0, linestyle='--', linewidth=0.8)
axes[1].set_ylabel('velocity (m/s)')
axes[1].legend(loc='upper right')
axes[1].set_title('Velocity is inferred, never measured')

# Control effort from the LQR
axes[2].plot(t, control_history, linewidth=1.5)
axes[2].axhline(0, linestyle='--', linewidth=0.8)
axes[2].set_ylabel('force u (N)')
axes[2].set_title('LQR control input')

# Filter uncertainty (diagonal of P) shrinking over time
axes[3].plot(t, P_history[:, 0], label='var(position)')
axes[3].plot(t, P_history[:, 1], label='var(velocity)')
axes[3].set_ylabel('variance')
axes[3].set_xlabel('time (s)')
axes[3].set_title('KF uncertainty collapses as measurements come in')
axes[3].legend(loc='upper right')

plt.tight_layout()
#plt.savefig('kalman_lqr_result.png', dpi=120)
#plt.show()
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches

fig2, (ax_cart, ax_pos) = plt.subplots(2, 1, figsize=(10, 5),
                                        gridspec_kw={'height_ratios': [1, 2]})

# top: the cart on a track
ax_cart.set_xlim(-2, 6)
ax_cart.set_ylim(-1, 1)
ax_cart.axhline(0, color='gray', linewidth=1)
ax_cart.axvline(0, color='green', linestyle='--', label='target')
ax_cart.set_yticks([])
ax_cart.set_title('cart')
cart = patches.Rectangle((0, -0.2), 0.4, 0.4, color='steelblue')
ax_cart.add_patch(cart)

# bottom: position over time, drawn progressively
ax_pos.set_xlim(0, T)
ax_pos.set_ylim(-1, 6)
ax_pos.axhline(0, color='green', linestyle='--')
ax_pos.set_xlabel('time (s)'); ax_pos.set_ylabel('position (m)')
line_true, = ax_pos.plot([], [], label='true', linewidth=2)
line_est,  = ax_pos.plot([], [], label='KF estimate', linewidth=1.5)
ax_pos.legend(loc='upper right')

def update(k):
    cart.set_x(true_history[k, 0] - 0.2)
    line_true.set_data(t[:k], true_history[:k, 0])
    line_est.set_data(t[:k], est_history[:k, 0])
    return cart, line_true, line_est

ani = FuncAnimation(fig2, update, frames=N, interval=dt*1000, blit=True)
#plt.show()
ani.save('cart.gif', writer='pillow', fps=20)

# Final sanity check — print a few numbers for the interview:
rms_pos_err = np.sqrt(np.mean((true_history[:,0] - est_history[:,0])**2))
rms_vel_err = np.sqrt(np.mean((true_history[:,1] - est_history[:,1])**2))
print(f"RMS position estimation error: {rms_pos_err:.4f} m")
print(f"RMS velocity estimation error: {rms_vel_err:.4f} m/s")
print(f"LQR gain K_lqr = {K_lqr}")
print(f"  -> u = {-K_lqr[0,0]:.2f}*pos_error + {-K_lqr[0,1]:.2f}*velocity")