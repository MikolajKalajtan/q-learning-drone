"""
Środowisko „Dron kurierski” (Stochastyczny Gridworld) do projektu z Q-learningu.
Interfejs wzorowany na bibliotece Gymnasium (reset, step), ale napisany w czystym NumPy.
"""

import numpy as np


# Mapa miasta 6x8:
# S - Start (baza), G - Cel (klient), # - Budynki, X - Strefa zagrożenia, . - Wolna przestrzeń
DEFAULT_MAP = [
    "........",  # Wiersz 0: bezpieczna strefa północna
    "........",  # Wiersz 1: bezpieczna strefa północna
    ".######.",  # Wiersz 2: zwarta zabudowa (oddziela objazd od skrótu)
    "........",  # Wiersz 3: krótki korytarz tuż nad liniami wysokiego napięcia
    "..XXXX..",  # Wiersz 4: strefa zakazu lotu / linie wysokiego napięcia
    "S.XXXX.G",  # Wiersz 5: Start (lewo), strefa zagrożenia (środek), Cel (prawo)
]


class DroneDeliveryEnv:
    """Stochastyczne środowisko siatkowe dla drona kurierskiego z podmuchami wiatru."""

    # Mapowanie numeru akcji na zmianę współrzędnych (wiersz, kolumna)
    ACTION_DELTAS = {
        0: (-1, 0),  # Góra
        1: (0, 1),   # Prawo
        2: (1, 0),   # Dół
        3: (0, -1),  # Lewo
    }
    ACTION_NAMES = {0: "Góra", 1: "Prawo", 2: "Dół", 3: "Lewo"}
    ACTION_ARROWS = {0: "↑", 1: "→", 2: "↓", 3: "←"}

    def __init__(
        self,
        grid_map: list[str] = None,
        wind_prob: float = 0.2,
        step_reward: float = -1.0,
        goal_reward: float = 100.0,
        crash_penalty: float = -100.0,
        max_steps: int = 100,
        seed: int = None,
    ):
        """
        Inicjalizacja środowiska.

        Parametry:
            grid_map: lista napisów opisujących planszę (domyślnie DEFAULT_MAP).
            wind_prob: prawdopodobieństwo p podmuchu wiatru (p/2 w lewo, p/2 w prawo).
            step_reward: koszt każdego ruchu (zużycie baterii).
            goal_reward: nagroda za dostarczenie paczki do celu G.
            crash_penalty: kara za wlot w strefę zagrożenia X.
            max_steps: maksymalna liczba kroków w jednym epizodzie (pojemność baterii).
            seed: ziarno generatora losowego dla powtarzalności eksperymentów.
        """
        if not 0.0 <= wind_prob <= 1.0:
            raise ValueError("Parametr wind_prob musi mieścić się w przedziale [0.0, 1.0].")

        self.grid = grid_map if grid_map is not None else DEFAULT_MAP
        self.n_rows = len(self.grid)
        self.n_cols = len(self.grid[0])
        self.n_states = self.n_rows * self.n_cols
        self.n_actions = 4

        self.wind_prob = wind_prob
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.crash_penalty = crash_penalty
        self.max_steps = max_steps

        # Generator losowy NumPy (pozwala dokładnie odtwarzać eksperymenty)
        self.rng = np.random.default_rng(seed)

        # Wyszukanie współrzędnych Startu (S) i Celu (G) na mapie
        self.start_pos = self._find_symbol("S")
        self.goal_pos = self._find_symbol("G")

        # Stan bieżący epizodu
        self.drone_pos = self.start_pos
        self.steps_taken = 0

    def _find_symbol(self, symbol: str) -> tuple[int, int]:
        """Znajduje współrzędne (wiersz, kolumna) podanego symbolu na mapie."""
        for r, row in enumerate(self.grid):
            for c, cell in enumerate(row):
                if cell == symbol:
                    return (r, c)
        raise ValueError(f"Nie znaleziono symbolu '{symbol}' na mapie.")

    def pos_to_state(self, pos: tuple[int, int]) -> int:
        """Zamienia parę współrzędnych (wiersz, kolumna) na pojedynczy numer stanu (0..47)."""
        r, c = pos
        return r * self.n_cols + c

    def state_to_pos(self, state: int) -> tuple[int, int]:
        """Zamienia numer stanu (0..47) z powrotem na współrzędne (wiersz, kolumna)."""
        return divmod(state, self.n_cols)

    def reset(self, seed: int = None) -> int:
        """
        Resetuje środowisko na początek nowego epizodu.
        Zwraca numer stanu startowego.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.drone_pos = self.start_pos
        self.steps_taken = 0
        return self.pos_to_state(self.drone_pos)

    def step(self, action: int) -> tuple[int, float, bool, dict]:
        """
        Wykonuje jeden krok czasowy w środowisku.

        Zwraca krotkę (next_state, reward, done, info):
            next_state: nowy numer stanu po wykonaniu ruchu,
            reward: otrzymana nagroda liczbowa,
            done: True, jeśli epizod się zakończył (cel, katastrofa lub brak baterii),
            info: słownik z detalami zdarzenia (przydatny do statystyk i wykresów).
        """
        # 1. Losowanie rzeczywistego kierunku ruchu (wpływ podmuchów wiatru)
        actual_action, drifted = self._apply_wind(action)

        # 2. Obliczenie docelowej pozycji na siatce
        dr, dc = self.ACTION_DELTAS[actual_action]
        cur_r, cur_c = self.drone_pos
        next_r, next_c = cur_r + dr, cur_c + dc

        # 3. Sprawdzenie kolizji z krawędzią mapy lub budynkiem (#)
        hit_wall = False
        out_of_bounds = not (0 <= next_r < self.n_rows and 0 <= next_c < self.n_cols)
        if out_of_bounds or self.grid[next_r][next_c] == "#":
            # Dron nie może wlecieć w budynek ani poza mapę — zostaje na miejscu
            next_r, next_c = cur_r, cur_c
            hit_wall = True

        self.drone_pos = (next_r, next_c)
        self.steps_taken += 1

        # 4. Ocena pola, na którym znalazł się dron, i wyznaczenie nagrody
        cell = self.grid[next_r][next_c]
        done = False

        if cell == "G":
            reward = self.goal_reward
            done = True
            event = "goal"
        elif cell == "X":
            reward = self.crash_penalty
            done = True
            event = "crash"
        elif self.steps_taken >= self.max_steps:
            reward = self.step_reward
            done = True
            event = "timeout"
        else:
            reward = self.step_reward
            event = "step"

        info = {
            "event": event,
            "pos": self.drone_pos,
            "intended_action": action,
            "actual_action": actual_action,
            "drifted": drifted,
            "hit_wall": hit_wall,
        }

        return self.pos_to_state(self.drone_pos), reward, done, info

    def _apply_wind(self, action: int) -> tuple[int, bool]:
        """
        Modeluje stochastyczny wiatr:
        - z prawd. (1 - wind_prob): akcja bez zmian,
        - z prawd. wind_prob / 2: zniesienie w lewo (prostopadle),
        - z prawd. wind_prob / 2: zniesienie w prawo (prostopadle).
        """
        if self.wind_prob == 0.0:
            return action, False

        roll = self.rng.random()
        if roll < 1.0 - self.wind_prob:
            return action, False
        elif roll < 1.0 - self.wind_prob / 2.0:
            return (action - 1) % 4, True
        else:
            return (action + 1) % 4, True

    def render_text(self) -> str:
        """Zwraca czytelny podgląd planszy z aktualną pozycją drona (D) w terminalu."""
        lines = []
        for r in range(self.n_rows):
            row_chars = []
            for c in range(self.n_cols):
                if (r, c) == self.drone_pos:
                    row_chars.append("D")
                else:
                    row_chars.append(self.grid[r][c])
            lines.append(" ".join(row_chars))
        return "\n".join(lines)


# --- Szybki test działania po uruchomieniu pliku bezpośrednio ---
if __name__ == "__main__":
    env = DroneDeliveryEnv(wind_prob=0.2, seed=42)
    state = env.reset()

    print("=== Podgląd planszy startowej (D = Dron) ===")
    print(env.render_text())
    print(f"\nLiczba stanów: {env.n_states}, liczba akcji: {env.n_actions}")
    print("\nSymulacja 10 losowych kroków z wiatrem p = 0.2:")

    total_reward = 0.0
    for step_idx in range(1, 11):
        action = int(env.rng.integers(0, env.n_actions))
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        wind_note = " [PODMUCH WIATRU!]" if info["drifted"] else ""
        print(
            f"Krok {step_idx:2d}: chciał {env.ACTION_NAMES[action]:5s} -> "
            f"poleciał {env.ACTION_NAMES[info['actual_action']]:5s}{wind_note} | "
            f"poz={info['pos']} | nagroda={reward:6.1f} | zdarzenie={info['event']}"
        )
        if done:
            break

    print(f"\nSuma nagród w teście: {total_reward:.1f}")
    print("\n=== Pozycja drona po teście ===")
    print(env.render_text())