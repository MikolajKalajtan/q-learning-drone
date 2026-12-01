"""
Moduł uruchamiający serię eksperymentów multi-seed dla projektu „Dron kurierski”
i zapisujący zagregowane wyniki do folderu results/ (pliki .csv oraz .npz).
"""

import os
import time
import numpy as np
import pandas as pd

from env import DroneDeliveryEnv
from q_learning import train_q_learning, evaluate_policy


# Folder docelowy na wyniki (utworzy się automatycznie)
RESULTS_DIR = "results"

# Domyślne ustawienia bazowe dla porównań (zmieniamy jeden czynnik naraz)
BASE_CONFIG = {
    "wind_prob": 0.2,
    "n_episodes": 1200,
    "alpha": 0.1,
    "gamma": 0.95,
    "epsilon_start": 1.0,
    "epsilon_min": 0.05,
    "epsilon_decay": 0.995,
    "epsilon_schedule": "exponential",
}

N_SEEDS = 20          # Liczba niezależnych przebiegów dla krzywych uczenia
N_SEEDS_GRID = 8      # Liczba przebiegów dla każdego pola w Grid Search
EVAL_EPISODES = 100   # Liczba epizodów testowych (epsilon = 0) po treningu


def run_multi_seed(
    label: str,
    n_seeds: int = N_SEEDS,
    base_seed: int = 1000,
    **overrides,
) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """
    Uruchamia trening Q-learning wielokrotnie dla różnych ziaren losowych
    i zwraca:
        curves_df: DataFrame z uśrednionymi krzywymi uczenia (średnia i odchylenie std),
        summary: słownik z wynikami końcowej ewaluacji polityki (epsilon = 0),
        mean_q_table: uśredniona tablica Q ze wszystkich przebiegów.
    """
    cfg = {**BASE_CONFIG, **overrides}
    n_ep = cfg["n_episodes"]

    all_rewards = np.zeros((n_seeds, n_ep), dtype=np.float64)
    all_steps = np.zeros((n_seeds, n_ep), dtype=np.float64)
    all_td_errors = np.zeros((n_seeds, n_ep), dtype=np.float64)
    all_epsilons = np.zeros((n_seeds, n_ep), dtype=np.float64)
    all_goals = np.zeros((n_seeds, n_ep), dtype=np.float64)
    all_crashes = np.zeros((n_seeds, n_ep), dtype=np.float64)

    q_tables = []
    eval_rewards = []
    eval_steps = []
    eval_success = []
    eval_crash = []

    for i in range(n_seeds):
        seed = base_seed + i
        env = DroneDeliveryEnv(wind_prob=cfg["wind_prob"], seed=seed)

        q_table, history = train_q_learning(
            env=env,
            n_episodes=n_ep,
            alpha=cfg["alpha"],
            gamma=cfg["gamma"],
            epsilon_start=cfg["epsilon_start"],
            epsilon_min=cfg["epsilon_min"],
            epsilon_decay=cfg["epsilon_decay"],
            epsilon_schedule=cfg["epsilon_schedule"],
            seed=seed,
        )

        all_rewards[i] = history["rewards"]
        all_steps[i] = history["steps"]
        all_td_errors[i] = history["mean_abs_td_error"]
        all_epsilons[i] = history["epsilons"]
        all_goals[i] = [1.0 if o == "goal" else 0.0 for o in history["outcomes"]]
        all_crashes[i] = [1.0 if o == "crash" else 0.0 for o in history["outcomes"]]
        q_tables.append(q_table)

        # Ewaluacja wyuczonej polityki zachłannej (epsilon = 0)
        stats = evaluate_policy(env, q_table, n_episodes=EVAL_EPISODES, seed=50_000 + i)
        eval_rewards.append(stats["mean_reward"])
        eval_steps.append(stats["mean_steps"])
        eval_success.append(stats["success_rate"])
        eval_crash.append(stats["crash_rate"])

    curves_df = pd.DataFrame({
        "config": label,
        "episode": np.arange(1, n_ep + 1),
        "reward_mean": np.mean(all_rewards, axis=0),
        "reward_std": np.std(all_rewards, axis=0),
        "steps_mean": np.mean(all_steps, axis=0),
        "steps_std": np.std(all_steps, axis=0),
        "td_error_mean": np.mean(all_td_errors, axis=0),
        "td_error_std": np.std(all_td_errors, axis=0),
        "epsilon": np.mean(all_epsilons, axis=0),
        "train_success_rate": np.mean(all_goals, axis=0),
        "train_crash_rate": np.mean(all_crashes, axis=0),
    })

    summary = {
        "config": label,
        "wind_prob": cfg["wind_prob"],
        "alpha": cfg["alpha"],
        "gamma": cfg["gamma"],
        "epsilon_schedule": cfg["epsilon_schedule"],
        "eval_reward_mean": float(np.mean(eval_rewards)),
        "eval_reward_std": float(np.std(eval_rewards)),
        "eval_steps_mean": float(np.mean(eval_steps)),
        "eval_success_rate": float(np.mean(eval_success)),
        "eval_crash_rate": float(np.mean(eval_crash)),
        "last100_train_reward": float(np.mean(all_rewards[:, -100:])),
    }

    mean_q_table = np.mean(q_tables, axis=0)
    return curves_df, summary, mean_q_table


def run_exp_wind() -> pd.DataFrame:
    """Eksperyment 1: Wpływ stochastyczności środowiska (prawdopodobieństwo wiatru p)."""
    print("[1/5] Eksperyment 1: wpływ wiatru (wind_prob)...")
    curves_list = []
    summaries = []
    q_tables_dict = {}

    for p in (0.0, 0.1, 0.2, 0.35):
        label = f"p = {p}"
        curves, summary, mean_q = run_multi_seed(label=label, wind_prob=p)
        curves_list.append(curves)
        summaries.append(summary)
        q_tables_dict[f"wind_{p}"] = mean_q

    pd.concat(curves_list, ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, "exp1_wind_curves.csv"), index=False
    )
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "exp1_wind_summary.csv"), index=False)
    np.savez(os.path.join(RESULTS_DIR, "exp1_wind_qtables.npz"), **q_tables_dict)
    return summary_df


def run_exp_alpha() -> pd.DataFrame:
    """Eksperyment 2: Wpływ współczynnika uczenia alpha na szybkość i stabilność."""
    print("[2/5] Eksperyment 2: wpływ współczynnika uczenia (alpha)...")
    curves_list = []
    summaries = []

    for alpha in (0.02, 0.1, 0.4, 0.8):
        label = f"alpha = {alpha}"
        curves, summary, _ = run_multi_seed(label=label, alpha=alpha)
        curves_list.append(curves)
        summaries.append(summary)

    pd.concat(curves_list, ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, "exp2_alpha_curves.csv"), index=False
    )
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "exp2_alpha_summary.csv"), index=False)
    return summary_df


def run_exp_gamma() -> pd.DataFrame:
    """Eksperyment 3: Wpływ współczynnika dyskontowania gamma na horyzont planowania."""
    print("[3/5] Eksperyment 3: wpływ współczynnika dyskontowania (gamma)...")
    curves_list = []
    summaries = []
    q_tables_dict = {}

    for gamma in (0.5, 0.85, 0.95, 0.99):
        label = f"gamma = {gamma}"
        curves, summary, mean_q = run_multi_seed(label=label, gamma=gamma)
        curves_list.append(curves)
        summaries.append(summary)
        q_tables_dict[f"gamma_{gamma}"] = mean_q

    pd.concat(curves_list, ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, "exp3_gamma_curves.csv"), index=False
    )
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "exp3_gamma_summary.csv"), index=False)
    np.savez(os.path.join(RESULTS_DIR, "exp3_gamma_qtables.npz"), **q_tables_dict)
    return summary_df


def run_exp_epsilon() -> pd.DataFrame:
    """Eksperyment 4: Porównanie strategii eksploracji epsilon-greedy."""
    print("[4/5] Eksperyment 4: porównanie strategii eksploracji (epsilon)...")
    strategies = [
        ("Wykładniczy (0.995)", {"epsilon_schedule": "exponential", "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_decay": 0.995}),
        ("Szybki wykł. (0.980)", {"epsilon_schedule": "exponential", "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_decay": 0.980}),
        ("Liniowy (1.0 -> 0.05)", {"epsilon_schedule": "linear", "epsilon_start": 1.0, "epsilon_min": 0.05}),
        ("Stały (eps = 0.1)", {"epsilon_schedule": "constant", "epsilon_start": 0.1, "epsilon_min": 0.1}),
    ]

    curves_list = []
    summaries = []

    for label, params in strategies:
        curves, summary, _ = run_multi_seed(label=label, **params)
        curves_list.append(curves)
        summaries.append(summary)

    pd.concat(curves_list, ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, "exp4_epsilon_curves.csv"), index=False
    )
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "exp4_epsilon_summary.csv"), index=False)
    return summary_df


def run_exp_grid_search() -> pd.DataFrame:
    """Eksperyment 5: Grid Search dla par (alpha, gamma) pod mapę ciepła."""
    print("[5/5] Eksperyment 5: Grid Search (alpha x gamma)...")
    alphas = (0.02, 0.05, 0.1, 0.2, 0.4, 0.7)
    gammas = (0.70, 0.85, 0.92, 0.96, 0.99)

    rows = []
    total = len(alphas) * len(gammas)
    done_count = 0

    for alpha in alphas:
        for gamma in gammas:
            label = f"a={alpha}_g={gamma}"
            _, summary, _ = run_multi_seed(
                label=label,
                n_seeds=N_SEEDS_GRID,
                n_episodes=1000,
                alpha=alpha,
                gamma=gamma,
            )
            rows.append(summary)
            done_count += 1
            if done_count % 6 == 0 or done_count == total:
                print(f"      Postęp Grid Search: {done_count}/{total}")

    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(os.path.join(RESULTS_DIR, "exp5_grid_search.csv"), index=False)
    return grid_df


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    start_time = time.time()

    s1 = run_exp_wind()
    s2 = run_exp_alpha()
    s3 = run_exp_gamma()
    s4 = run_exp_epsilon()
    s5 = run_exp_grid_search()

    elapsed = time.time() - start_time
    print(f"\nGotowe! Wszystkie eksperymenty zakończone w {elapsed:.1f} s.")
    print(f"Wyniki zapisano w folderze: {os.path.abspath(RESULTS_DIR)}\n")

    print("=== Szybkie podsumowanie: Eksperyment 1 (Wiatr) ===")
    print(
        s1[["config", "eval_reward_mean", "eval_steps_mean", "eval_success_rate", "eval_crash_rate"]]
        .to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    print("\n=== Top 5 konfiguracji z Grid Search (wg nagrody testowej) ===")
    top5 = s5.sort_values("eval_reward_mean", ascending=False).head(5)
    print(
        top5[["alpha", "gamma", "eval_reward_mean", "eval_success_rate", "eval_steps_mean"]]
        .to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )