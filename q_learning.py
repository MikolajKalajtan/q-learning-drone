"""
Implementacja tablicowego algorytmu Q-learning (Watkins, 1989)
dla środowiska „Dron kurierski” wraz z logowaniem metryk do eksperymentów.
"""

import numpy as np
from env import DroneDeliveryEnv


def select_action_epsilon_greedy(
    q_table: np.ndarray,
    state: int,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """
    Wybór akcji metodą epsilon-greedy:
    - z prawd. epsilon: eksploracja (losowa akcja),
    - z prawd. (1 - epsilon): eksploatacja (akcja o najwyższej wartości Q).
    Remisy wśród najlepszych akcji są rozstrzygane losowo, by uniknąć
    sztucznego faworyzowania akcji o numerze 0 (Góra) na początku nauki.
    """
    if rng.random() < epsilon:
        return int(rng.integers(0, q_table.shape[1]))

    q_values = q_table[state]
    max_q = np.max(q_values)
    best_actions = np.flatnonzero(np.isclose(q_values, max_q))
    return int(rng.choice(best_actions))


def update_epsilon(
    epsilon: float,
    episode: int,
    n_episodes: int,
    epsilon_start: float,
    epsilon_min: float,
    epsilon_decay: float,
    schedule: str = "exponential",
) -> float:
    """Oblicza wartość parametru eksploracji epsilon dla kolejnego epizodu."""
    if schedule == "constant":
        return epsilon_start
    if schedule == "exponential":
        return max(epsilon_min, epsilon * epsilon_decay)
    if schedule == "linear":
        progress = min(1.0, (episode + 1) / max(1, n_episodes))
        return max(epsilon_min, epsilon_start - progress * (epsilon_start - epsilon_min))

    raise ValueError(f"Nieznany harmonogram epsilon: '{schedule}'.")


def train_q_learning(
    env: DroneDeliveryEnv,
    n_episodes: int = 1500,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    epsilon_schedule: str = "exponential",
    seed: int = None,
    snapshot_episodes: list[int] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Trenuje agenta Q-learning (off-policy, model-free) w podanym środowisku.

    Zwraca:
        q_table: wyuczona macierz Q o wymiarach (liczba_stanów, liczba_akcji),
        history: słownik z metrykami z każdego epizodu (gotowy do wykresów).
            Gdy podano snapshot_episodes, history zawiera dodatkowy klucz
            "q_snapshots" z kopiami tablicy Q dla wskazanych epizodów.
    """
    rng = np.random.default_rng(seed)

    # Inicjalizacja tablicy Q zerami
    q_table = np.zeros((env.n_states, env.n_actions), dtype=np.float64)

    # Struktury do zbierania metryk uczenia
    rewards_history = np.zeros(n_episodes, dtype=np.float64)
    steps_history = np.zeros(n_episodes, dtype=np.int32)
    epsilons_history = np.zeros(n_episodes, dtype=np.float64)
    td_error_history = np.zeros(n_episodes, dtype=np.float64)
    outcomes_history = []

    epsilon = epsilon_start
    snapshot_set = set(snapshot_episodes or [])
    q_snapshots = {}

    # === Główna pętla epizodów ===
    for episode in range(n_episodes):
        # Reset środowiska (przekazujemy pod-ziarno dla pełnej powtarzalności)
        ep_seed = int(rng.integers(0, 2**31 - 1)) if seed is not None else None
        state = env.reset(seed=ep_seed)

        total_reward = 0.0
        steps = 0
        td_errors_sum = 0.0
        done = False
        event = "timeout"

        # === Pętla kroków wewnątrz epizodu ===
        while not done:
            # 1. Wybór akcji według polityki zachowania (epsilon-greedy)
            action = select_action_epsilon_greedy(q_table, state, epsilon, rng)

            # 2. Wykonanie kroku w stochastycznym środowisku
            next_state, reward, done, info = env.step(action)
            event = info["event"]

            # 3. Aktualizacja wartości Q (równanie Watkinsa, off-policy)
            # Dla stanów terminalnych (cel/katastrofa) przyszła wartość wynosi 0.
            # Dla wyczerpania limitu kroków (timeout) zachowujemy dyskontowane max Q.
            is_terminal = event in ("goal", "crash")
            best_next_q = 0.0 if is_terminal else float(np.max(q_table[next_state]))
            td_target = reward + gamma * best_next_q
            td_error = td_target - q_table[state, action]

            q_table[state, action] += alpha * td_error

            # Zbieranie statystyk kroku
            state = next_state
            total_reward += reward
            steps += 1
            td_errors_sum += abs(td_error)

        # Zapis metryk z zakończonego epizodu
        rewards_history[episode] = total_reward
        steps_history[episode] = steps
        epsilons_history[episode] = epsilon
        td_error_history[episode] = td_errors_sum / max(1, steps)
        outcomes_history.append(event)

        if episode + 1 in snapshot_set:
            q_snapshots[episode + 1] = q_table.copy()

        # Aktualizacja poziomu eksploracji przed kolejnym epizodem
        epsilon = update_epsilon(
            epsilon=epsilon,
            episode=episode,
            n_episodes=n_episodes,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            schedule=epsilon_schedule,
        )

    history = {
        "rewards": rewards_history,
        "steps": steps_history,
        "epsilons": epsilons_history,
        "mean_abs_td_error": td_error_history,
        "outcomes": outcomes_history,
    }
    if snapshot_episodes is not None:
        history["q_snapshots"] = q_snapshots
    return q_table, history


def evaluate_policy(
    env: DroneDeliveryEnv,
    q_table: np.ndarray,
    n_episodes: int = 200,
    seed: int = 123,
) -> dict:
    """
    Ocenia wyuczoną politykę zachłanną (epsilon = 0, brak eksploracji)
    na serii niezależnych epizodów testowych.
    """
    rng = np.random.default_rng(seed)
    rewards = []
    steps_list = []
    counts = {"goal": 0, "crash": 0, "timeout": 0}

    for _ in range(n_episodes):
        state = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        total_reward = 0.0
        steps = 0
        done = False
        event = "timeout"

        while not done:
            action = select_action_epsilon_greedy(q_table, state, epsilon=0.0, rng=rng)
            state, reward, done, info = env.step(action)
            total_reward += reward
            steps += 1
            event = info["event"]

        rewards.append(total_reward)
        steps_list.append(steps)
        counts[event] += 1

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(steps_list)),
        "success_rate": counts["goal"] / n_episodes,
        "crash_rate": counts["crash"] / n_episodes,
        "timeout_rate": counts["timeout"] / n_episodes,
    }


def render_policy_text(env: DroneDeliveryEnv, q_table: np.ndarray) -> str:
    """Wyświetla w terminalu strzałki optymalnych akcji wyuczonych na planszy."""
    lines = []
    for r in range(env.n_rows):
        row_chars = []
        for c in range(env.n_cols):
            cell = env.grid[r][c]
            if cell in ("#", "X", "G"):
                row_chars.append(cell)
            else:
                state = env.pos_to_state((r, c))
                best_action = int(np.argmax(q_table[state]))
                row_chars.append(env.ACTION_ARROWS[best_action])
        lines.append(" ".join(row_chars))
    return "\n".join(lines)


# --- Szybki test porównawczy: brak wiatru vs wiatr p = 0.2 ---
if __name__ == "__main__":
    for wind in (0.0, 0.2):
        print(f"\n================ TEST: wind_prob = {wind} ================")
        env = DroneDeliveryEnv(wind_prob=wind, seed=42)
        q_table, history = train_q_learning(
            env,
            n_episodes=2000,
            alpha=0.1,
            gamma=0.95,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.995,
            seed=42,
        )
        stats = evaluate_policy(env, q_table, n_episodes=200, seed=99)

        print(f"Średnia nagroda (test):  {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
        print(f"Średnia liczba kroków:   {stats['mean_steps']:.2f}")
        print(f"Skuteczność dostaw (G):  {stats['success_rate'] * 100:.1f}%")
        print(f"Odsetek katastrof (X):   {stats['crash_rate'] * 100:.1f}%")
        print("\nWyuczona polityka (strzałki optymalnych ruchów):")
        print(render_policy_text(env, q_table))