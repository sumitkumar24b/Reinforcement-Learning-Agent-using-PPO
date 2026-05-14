import numpy as np

def policy_action(params: np.ndarray, observation: np.ndarray) -> int:
    obs_mean = params[0:8]
    obs_var  = params[8:16]
    obs_norm = (observation - obs_mean) / (np.sqrt(obs_var) + 1e-8)

    idx = 16

    W1 = params[idx : idx + 8 * 128].reshape(8, 128);  idx += 8 * 128
    b1 = params[idx : idx + 128];                       idx += 128
    h1 = np.maximum(0.0, obs_norm @ W1 + b1)

    W2 = params[idx : idx + 128 * 64].reshape(128, 64); idx += 128 * 64
    b2 = params[idx : idx + 64];                        idx += 64
    h2 = np.maximum(0.0, h1 @ W2 + b2)

    W3 = params[idx : idx + 64 * 4].reshape(64, 4);     idx += 64 * 4
    b3 = params[idx : idx + 4]
    logits = h2 @ W3 + b3

    return int(np.argmax(logits))