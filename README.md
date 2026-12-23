# q-learning-drone

Projekt edukacyjny demonstrujący tablicowy algorytm Q-learning w stochastycznym środowisku siatkowym „Dron kurierski”. Dron startuje w polu `S`, musi dotrzeć do pola `G`, omijając budynki `#` i strefę zakazu `X`. Podmuchy wiatru mogą znieść ruch w lewo lub w prawo.

## Struktura projektu

- `env.py` - środowisko `DroneDeliveryEnv`, mapa `DEFAULT_MAP`, ruchy, wiatr, nagrody i stany.
- `q_learning.py` - epsilon-greedy, aktualizacja tablicy Q, trening, ewaluacja oraz migawki Q.
- `experiments.py` - eksperymenty na wielu ziarnach i zapis wyników do `results/`.
- `plots.ipynb` - konfiguracja stylu, mapy Q i polityki, wykresy parametrów oraz animacja GIF.
- `results/` - gotowe krzywe CSV, podsumowania i tablice Q z eksperymentów.
- `figures/` - wygenerowane wykresy i animacje projektu.

## Instalacja

```powershell
python -m pip install -r requirements.txt
```

Projekt wykorzystuje wyłącznie NumPy, pandas, matplotlib, seaborn i Pillow.

## Uruchomienie eksperymentów i notebooka

Uruchom eksperymenty:

```powershell
python experiments.py
```

Następnie uruchom komórki `plots.ipynb` w Jupyterze lub VS Code. Notebook zapisuje gotowe obrazy do katalogu `figures/`.

## Najważniejsze wyniki

- `01_mapa_srodowiska.png` - mapa planszy i oznaczenia pól.
- `02_wplyw_wiatru_krzywe.png` - wpływ wiatru na przebieg uczenia.
- `03_polityka_wiatr_porownanie.png` - mapa wartości Q i strzałki polityki dla p = 0.0 i p = 0.2.
- `04_wplyw_parametrow.png` - porównanie wpływu współczynników gamma i alpha.
- `05_ewolucja_q_learning.gif` - ewolucja tablicy Q i polityki podczas treningu.

Pozostałe wykresy są również zachowane dla szczegółowego porównania eksperymentów.