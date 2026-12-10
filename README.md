# Algorytmy LLM od środka

Seria interaktywnych tutoriali objaśniających algorytmy używane w dużych modelach językowych.
Każdy tutorial to jeden notatnik [marimo](https://marimo.io) (zwykły plik `.py`) uruchamiany lokalnie
z PyTorchem: prawdziwy autograd i kod bliski rzeczywistym implementacjom, więc eksperymenty typu
„zmień funkcję straty i zobacz, co się stanie” to edycja jednej komórki.

## Notatniki

| # | Notatnik | Temat | Źródła |
|---|---|---|---|
| 01 | [`notebooks/01_gsq_quantization.py`](notebooks/01_gsq_quantization.py) | **GSQ** — kwantyzacja skalarna wag przez próbkowanie Gumbel-Softmax; porównanie z RTN/GPTQ; rozdział o kwantyzacji wektorowej i kratowej (trellis) | [arXiv:2604.18556](https://arxiv.org/abs/2604.18556), [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ) |

Każdy notatnik ma ten sam szkielet:

1. **Intuicja i teoria** — jaki problem algorytm rozwiązuje, wzory, odniesienia do pracy źródłowej.
2. **Minimalna implementacja** — kilkadziesiąt linii na zabawkowej warstwie, bez frameworkowej otoczki.
3. **Interaktywne wykresy** — suwaki dla kluczowych parametrów.
4. **Eksperymenty** — gotowe komórki do modyfikacji i porównanie z prostszą metodą bazową.

## Instalacja (venv przez uv)

Wymagania: Python ≥ 3.10 i [uv](https://docs.astral.sh/uv/). Jeśli nie masz uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

(na Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`).

Sklonuj repozytorium i wejdź do katalogu:

```bash
git clone https://github.com/TomekBarabasz/algorithm-explanation.git
```

```bash
cd algorithm-explanation
```

### Wariant A — najkrócej

`uv sync` tworzy `.venv` i instaluje zależności z `pyproject.toml` (marimo, PyTorch, NumPy, Matplotlib):

```bash
uv sync
```

Na Linuksie domyślne koło PyTorcha z PyPI zawiera biblioteki CUDA (kilka GB). Notatniki liczą się
na CPU w ułamkach sekund, więc GPU nie jest potrzebne — jeśli chcesz lżejszej instalacji, użyj wariantu B.

### Wariant B — ręcznie, z PyTorchem tylko na CPU

```bash
uv venv
```

```bash
uv pip install marimo numpy matplotlib
```

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Uruchamianie notatnika

Tryb edycji — widzisz i zmieniasz kod, suwaki działają na żywo (otwiera się karta przeglądarki):

```bash
uv run marimo edit notebooks/01_gsq_quantization.py
```

Tryb aplikacji — sam tekst, suwaki i wykresy, bez kodu:

```bash
uv run marimo run notebooks/01_gsq_quantization.py
```

Jeśli instalowałeś wariantem B, pomiń `uv run` (które zsynchronizowałoby środowisko z `pyproject.toml`
i podmieniło PyTorcha) i wywołaj marimo bezpośrednio z venv:

```bash
.venv/bin/marimo edit notebooks/01_gsq_quantization.py
```

(na Windows: `.venv\Scripts\marimo edit notebooks\01_gsq_quantization.py`).

Notatnik to zwykły skrypt Pythona, więc można też sprawdzić, czy wykonuje się bez błędów, bez przeglądarki:

```bash
.venv/bin/python notebooks/01_gsq_quantization.py
```

### Wskazówki do pracy z marimo

- Notatnik jest **reaktywny**: zmiana suwaka albo edycja komórki automatycznie przelicza wszystkie
  komórki zależne. Nie ma „ukrytego stanu” jak w Jupyterze.
- Komórki rysujące wykresy i komórki z tekstem mają zwinięty kod — kliknij komórkę, żeby go zobaczyć.
  Komórki z implementacją algorytmu i z eksperymentami są rozwinięte.
- Pierwsze otwarcie notatnika 01 trwa ok. pół minuty (uruchamiają się wszystkie eksperymenty);
  potem każda zmiana przelicza tylko to, co od niej zależy.
- Plik `.py` jest czytelny w `git diff` — zmiany w eksperymentach dobrze się wersjonują.

## Jak dodać kolejny notatnik

1. Utwórz `notebooks/NN_nazwa.py` poleceniem `uv run marimo edit notebooks/NN_nazwa.py`.
2. Zachowaj szkielet czterech części (teoria → implementacja → interaktywne wykresy → eksperymenty).
3. Sprawdź plik: `uv run marimo check notebooks/NN_nazwa.py` oraz uruchom go jako skrypt.
4. Dopisz wiersz do tabeli „Notatniki” powyżej.

## Licencja

MIT — zob. [LICENSE](LICENSE).
