import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="GSQ — kwantyzacja przez Gumbel-Softmax")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # GSQ: kwantyzacja skalarna modeli językowych przez próbkowanie Gumbel-Softmax

    **Seria „Algorytmy LLM od środka”, notatnik 01.**
    Praca źródłowa: Dadgarnia, Tabesh, Nikdan, Helcig, Kurtić, Kleinegger, Alistarh —
    *GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling*,
    [arXiv:2604.18556](https://arxiv.org/abs/2604.18556) ·
    kod referencyjny: [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ).

    ## Po co ten notatnik

    Modele językowe uruchamiane lokalnie są dziś rutynowo ściskane do **2–3 bitów na wagę**.
    Są na to dwie rodziny metod:

    | | „pierwsza fala”: kwantyzacja **skalarna** | „druga fala”: kwantyzacja **wektorowa / kratowa (trellis)** |
    |---|---|---|
    | przykłady | RTN, GPTQ, AWQ, GGUF K-Quants | AQLM, QuIP#, GPTVQ, QTIP, PV-Tuning |
    | idea | każda waga osobno → mała, równomierna siatka | grupy wag kodowane wspólnie (słownik albo krata) |
    | wdrożenie | proste, szybkie jądra INT | trudne: słowniki, dekodery, brak gotowych jąder |
    | dokładność przy 2 bitach | „ściana błędu” | wyraźnie lepsza |

    GSQ stawia pytanie: **czy ta luka jest fundamentalna, czy to tylko kwestia słabej optymalizacji?**
    Odpowiedź autorów: w dużej mierze to *luka optymalizacyjna*. Jeżeli wybór punktu siatki dla
    każdej wagi potraktować jako problem dyskretnej optymalizacji i rozwiązać go porządnie
    (relaksacja Gumbel-Softmax + uczenie skal grup), zwykła symetryczna siatka skalarna odrabia
    większość straty do metod wektorowych — a format wyjściowy pozostaje banalny.

    ## Mapa notatnika

    1. **Intuicja i teoria** — problem, wzory, każda decyzja projektowa GSQ po kolei, z suwakami.
    2. **Minimalna implementacja** — RTN, GPTQ, optymalizator Lion i kwantyzator GSQ na zabawkowej warstwie, w czystym PyTorchu.
    3. **Interaktywne laboratorium** — trenujesz GSQ na żywo i oglądasz, co dzieje się z przypisaniami.
    4. **Eksperymenty** — gotowe komórki: zmień funkcję straty, estymator, optymalizator, inicjalizację; porównanie z rozwiązaniem optymalnym (brute force).
    5. **Kwantyzacja wektorowa i kratowa** — czym różni się od skalarnej/GSQ i dlaczego jest trudna w implementacji (z działającymi mini-implementacjami).
    6. **Podsumowanie, zadania, literatura.**

    > **Jak czytać.** Notatnik jest reaktywny: ruszasz suwakiem — przeliczają się wszystkie zależne
    > komórki. W trybie edycji (`marimo edit`) komórki z kodem implementacji i eksperymentów są widoczne
    > i edytowalne, a komórki rysujące wykresy — zwinięte (kliknij, żeby podejrzeć). W trybie `marimo run`
    > widać sam tekst, suwaki i wykresy. Wszystko liczy się na CPU; pojedynczy trening trwa około sekundy.
    """)
    return


@app.cell
def _():
    import math
    import time

    import marimo as mo
    import numpy as np
    import torch
    import torch.nn.functional as F
    from matplotlib.figure import Figure

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    return F, Figure, math, mo, np, time, torch


@app.cell(hide_code=True)
def _(Figure):
    # Wspólny styl wykresów: stała paleta (kolor = tożsamość serii), cienkie znaczniki, dyskretna siatka.
    PAL = {
        "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
        "magenta": "#ee7fac", "green": "#008a17", "violet": "#6a4ce2", "red": "#ec4647",
        "ink": "#191919", "muted": "#666666", "grid": "#e6e6e6",
    }
    # Metody mają stałe kolory w całym notatniku.
    C_RTN, C_GPTQ, C_GSQ, C_OPT = PAL["orange"], PAL["aqua"], PAL["blue"], PAL["violet"]

    def new_fig(ncols=1, nrows=1, w=9.0, h=3.4, **kw):
        fig = Figure(figsize=(w, h), dpi=110, layout="constrained")
        axes = fig.subplots(nrows, ncols, squeeze=False, **kw)
        for ax in axes.ravel():
            ax.grid(True, color=PAL["grid"], linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#bbbbbb")
            ax.tick_params(colors=PAL["muted"], labelsize=8.5)
        flat = axes.ravel()
        return fig, (flat[0] if len(flat) == 1 else flat)

    def titled(ax, title, xlabel=None, ylabel=None):
        ax.set_title(title, fontsize=10, color=PAL["ink"], loc="left")
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=9, color=PAL["muted"])
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9, color=PAL["muted"])

    def legend(ax, **kw):
        ax.legend(frameon=False, fontsize=8.5, labelcolor=PAL["ink"], **kw)

    return C_GPTQ, C_GSQ, C_OPT, C_RTN, PAL, legend, new_fig, titled


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 1. Intuicja i teoria

    ## 1.1 Problem: wagi na siatce

    Warstwa liniowa ma wagi $w \in \mathbb{R}^d$ w 16 bitach. Chcemy zapisać każdą wagę na $b$ bitach,
    czyli jako jeden z $2^b$ punktów siatki. W **symetrycznej kwantyzacji skalarnej z grupami**
    (format GSQ i większości jąder INT):

    $$\hat w_i = s_{g(i)} \cdot q_i, \qquad q_i \in \mathcal{G}_b, \qquad \mathcal{G}_2 = \{-2,-1,0,1\},$$

    gdzie $q_i$ to mała liczba całkowita (to ją przechowujemy), a $s_{g(i)}$ to **skala** wspólna dla
    grupy kolejnych wag w wierszu (w pracy: 128 wag). Nie ma punktu zerowego (*zero-point*) —
    siatka jest sztywna, jedyny ciągły parametr to skala.

    **Rachunek bitów.** Przy 2 bitach i grupie 128 jedna 16-bitowa skala kosztuje $16/128 = 0{,}125$
    bita na wagę, stąd $2{,}13$ bpp w tabelach pracy (3 bity → $3{,}13$; ternarna → $\log_2 3 + 0{,}125 \approx 1{,}71$).
    Metody bazowe z punktem zerowym płacą $2{,}25$.

    **Cel** (równanie 1 w pracy). Nie zależy nam na tym, żeby wagi były blisko oryginału, tylko żeby
    *wyjście* warstwy (lub bloku) $f$ się nie zmieniło na danych kalibracyjnych $x$:

    $$\hat w = \arg\min_{\bar w}\ \lVert f(x;\bar w) - f(x; w)\rVert_F^2 \quad \text{p.w.} \quad \bar w \in \mathcal{C}.$$

    Dla pojedynczej warstwy liniowej $f(x;w)=Xw$ to forma kwadratowa:

    $$\lVert X\bar w - Xw\rVert^2 = (\bar w - w)^\top H (\bar w - w), \qquad H = X^\top X .$$

    To $H$ (macierz drugich momentów aktywacji) decyduje, które błędy są drogie, a które tanie —
    i które błędy **mogą się nawzajem znosić**.

    ## 1.2 Dlaczego zaokrąglanie do najbliższego (RTN) nie wystarcza

    RTN wybiera dla każdej wagi najbliższy punkt siatki. Byłoby to optymalne, gdyby $H$ było
    diagonalne (niezależne wejścia). Ale aktywacje w sieci są silnie skorelowane. Poniżej dwie wagi
    i dwa wejścia o korelacji $\rho$: elipsy to poziomice prawdziwej straty wokół oryginalnej wagi (krzyżyk).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    demo2d_rho = mo.ui.slider(-0.98, 0.98, 0.02, value=0.9, label="korelacja wejść ρ", show_value=True)
    demo2d_w1 = mo.ui.slider(-2.0, 1.0, 0.05, value=0.4, label="waga w₁", show_value=True)
    demo2d_w2 = mo.ui.slider(-2.0, 1.0, 0.05, value=0.4, label="waga w₂", show_value=True)
    mo.hstack([demo2d_rho, demo2d_w1, demo2d_w2], justify="start", gap=2)
    return demo2d_rho, demo2d_w1, demo2d_w2


@app.cell(hide_code=True)
def _(C_OPT, C_RTN, PAL, demo2d_rho, demo2d_w1, demo2d_w2, mo, new_fig, np, titled):
    _rho, _w = demo2d_rho.value, np.array([demo2d_w1.value, demo2d_w2.value])
    _H = np.array([[1.0, _rho], [_rho, 1.0]])
    _g = np.array([-2.0, -1.0, 0.0, 1.0])
    _pts = np.array([[a, b] for a in _g for b in _g])
    _loss = np.einsum("ni,ij,nj->n", _pts - _w, _H, _pts - _w)
    _rtn = np.clip(np.round(_w), -2, 1)
    _opt = _pts[_loss.argmin()]
    _l_rtn = float((_rtn - _w) @ _H @ (_rtn - _w))
    _l_opt = float(_loss.min())

    _fig, _ax = new_fig(w=5.2, h=4.6)
    _xx, _yy = np.meshgrid(np.linspace(-2.6, 1.6, 200), np.linspace(-2.6, 1.6, 200))
    _d = np.stack([_xx - _w[0], _yy - _w[1]], -1)
    _zz = np.einsum("...i,ij,...j->...", _d, _H, _d)
    _ax.contour(_xx, _yy, _zz, levels=[0.05, 0.2, 0.5, 1.0, 2.0, 4.0], colors="#b9c7d8", linewidths=0.9)
    _ax.scatter(_pts[:, 0], _pts[:, 1], s=26, color="#c4c4c4", zorder=2, label="punkty siatki")
    _ax.scatter(*_w, marker="x", s=70, color=PAL["ink"], zorder=4, label="oryginalna waga w")
    _ax.scatter(*_rtn, s=150, facecolors="none", edgecolors=C_RTN, linewidths=2.2, zorder=3, label="RTN (najbliższy)")
    _ax.scatter(*_opt, s=60, color=C_OPT, zorder=5, label="minimum straty wyjścia")
    _ax.set_aspect("equal")
    titled(_ax, "Dwie wagi, siatka 2-bitowa, poziomice straty wyjścia", "q₁", "q₂")
    _ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))

    _same = np.allclose(_rtn, _opt)
    _msg = (
        "RTN i optimum **pokrywają się** — zwiększ |ρ| albo przesuń wagę w pobliże środka oczka siatki."
        if _same
        else f"RTN wybiera {tuple(int(v) for v in _rtn)}, ale strata wyjścia jest najmniejsza w "
        f"{tuple(int(v) for v in _opt)}: **{_l_rtn:.3f} → {_l_opt:.3f}** "
        f"({_l_rtn / max(_l_opt, 1e-9):.1f}× mniej). Błąd jednej wagi został *celowo* skompensowany błędem drugiej."
    )
    mo.hstack([_fig, mo.md(
        f"""
        **Co widać.** Przy skorelowanych wejściach elipsy są wydłużone: przesunięcie obu wag w
        „tanim” kierunku prawie nie zmienia wyjścia, w „drogim” — bardzo.

        {_msg}

        To jest cała istota: **optymalne zaokrąglenie wagi zależy od tego, jak zaokrąglono pozostałe.**
        Przy $d$ wagach i $2^b$ poziomach mamy $(2^b)^d$ kombinacji — dla jednej warstwy LLM
        to liczba z milionami cyfr. GPTQ przeszukuje tę przestrzeń zachłannie (kolumna po kolumnie),
        GSQ — gradientowo, wszystkie wagi naraz.
        """)], widths=[1.1, 1], gap=1.5)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.3 Jak różniczkować wybór dyskretny? Sztuczka Gumbel-Max

    Chcemy uczyć się gradientowo *który punkt siatki wybrać*. Dajmy każdej wadze wektor
    **logitów** $\ell = (\ell_1,\dots,\ell_K)$ — po jednym na kandydata $d_k \in \mathcal{D}$
    (dla 2 bitów $K=4$). Logity definiują rozkład kategoryczny $\mathrm{softmax}(\kappa\ell)$, gdzie
    $\kappa>0$ to **skala logitów**.

    Sztuczka Gumbel-Max mówi, że z tego rozkładu można losować, dodając do logitów niezależny szum
    $g_k \sim \mathrm{Gumbel}(0,1)$ i biorąc argmax:

    $$\Pr\Big[\arg\max_j\,\{\kappa\ell_j + g_j\} = i\Big] = \frac{\exp(\kappa\ell_i)}{\sum_j \exp(\kappa\ell_j)}, \qquad g = -\log(-\log u),\ u\sim U(0,1).$$

    Cała losowość została „wypchnięta” do szumu niezależnego od parametrów — parametry $\ell$ wchodzą
    do wyniku deterministycznie. Sprawdź to empirycznie: ustaw logity, a histogram 20 000 losowań
    argmax pokryje się z softmaxem.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    gm_l = mo.ui.array(
        [mo.ui.slider(-1.0, 1.0, 0.05, value=v, label=f"ℓ dla {d:+d}", show_value=True)
         for d, v in zip((-2, -1, 0, 1), (-0.6, 0.3, 0.5, -0.2))]
    )
    gm_kappa = mo.ui.slider(0.1, 10.0, 0.1, value=2.0, label="skala logitów κ", show_value=True)
    gm_tau = mo.ui.slider(0.02, 3.0, 0.02, value=1.0, label="temperatura τ", show_value=True)
    mo.hstack([mo.vstack(list(gm_l)), mo.vstack([gm_kappa, gm_tau])], justify="start", gap=3)
    return gm_kappa, gm_l, gm_tau


@app.cell(hide_code=True)
def _(F, PAL, gm_kappa, gm_l, new_fig, titled, torch):
    _g = torch.Generator().manual_seed(0)
    _l = torch.tensor(gm_l.value)
    _vals = torch.tensor([-2.0, -1.0, 0.0, 1.0])
    _n = 20000
    _noise = -torch.log(-torch.log(torch.rand(_n, 4, generator=_g) + 1e-8) + 1e-8)
    _idx = (gm_kappa.value * _l + _noise).argmax(-1)
    _emp = torch.bincount(_idx, minlength=4).float() / _n
    _the = F.softmax(gm_kappa.value * _l, -1)

    _fig, _ax = new_fig(w=6.2, h=2.9)
    _x = torch.arange(4).float()
    _ax.bar(_x - 0.2, _the, width=0.36, color=PAL["blue"], label="softmax(κℓ) — teoria")
    _ax.bar(_x + 0.2, _emp, width=0.36, color=PAL["orange"], label="argmax(κℓ + g) — 20 000 losowań")
    _ax.set_xticks(_x, [f"{int(v):+d}" for v in _vals])
    titled(_ax, "Gumbel-Max: częstość wyboru punktu siatki", "kandydat d", "prawdopodobieństwo")
    _ax.legend(frameon=False, fontsize=8.5)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.4 Relaksacja Gumbel-Softmax (algorytm 1 w pracy)

    Argmax nadal nie ma gradientu. Zastępujemy go softmaxem z **temperaturą** $\tau$ i zamiast jednego
    kandydata zwracamy ich *mieszankę*:

    $$p_i = \frac{\exp\big((\kappa\ell_i + g_i)/\tau\big)}{\sum_j \exp\big((\kappa\ell_j + g_j)/\tau\big)}, \qquad \tilde d = \sum_i p_i\, d_i .$$

    „Miękka” waga $\tilde d$ leży *pomiędzy* punktami siatki i jest różniczkowalna względem $\ell$.
    Dwa pokrętła robią dwie różne rzeczy — to najważniejsza rzecz do zrozumienia w GSQ:

    * **$\kappa$ (skala logitów)** ustala, *z jakim prawdopodobieństwem* który kandydat wygrywa.
      Małe $\kappa$ → szum dominuje, eksploracja. Duże $\kappa$ → logity dominują, wynik deterministyczny.
    * **$\tau$ (temperatura)** ustala, *jak miękka* jest pojedyncza próbka. Duże $\tau$ → gładka mieszanka,
      duże gradienty, ale wartość daleka od siatki. $\tau \to 0$ → próbka staje się one-hot (dokładnie próbka kategoryczna).

    GSQ wyżarza oba liniowo: $\tau: 2 \to 0{,}05$ (w dół), $\kappa: 100 \to 500$ (w górę). Na początku
    sieć widzi miękkie, zaszumione wagi i może „przymierzać” konkurencyjne przypisania; na końcu próbki
    są praktycznie dyskretne i zgodne z argmaxem logitów. **Do wdrożenia szum się wyrzuca i bierze
    $\arg\max_i \ell_i$.**

    Użyj suwaków κ i τ z poprzedniej sekcji (te same logity). Lewy wykres: rozkład miękkiej wartości
    $\tilde d$ w 4000 losowań. Prawy: cztery przykładowe próbki $p$.
    """)
    return


@app.cell(hide_code=True)
def _(F, PAL, gm_kappa, gm_l, gm_tau, mo, new_fig, titled, torch):
    _g = torch.Generator().manual_seed(1)
    _l = torch.tensor(gm_l.value)
    _vals = torch.tensor([-2.0, -1.0, 0.0, 1.0])
    _noise = -torch.log(-torch.log(torch.rand(4000, 4, generator=_g) + 1e-8) + 1e-8)
    _p = F.softmax((gm_kappa.value * _l + _noise) / gm_tau.value, -1)
    _d = _p @ _vals
    _onehot = (_p.max(-1).values > 0.99).float().mean().item()
    _agree = (_p.argmax(-1) == _l.argmax()).float().mean().item()

    _fig, _axs = new_fig(ncols=2, w=9.4, h=3.0)
    _axs[0].hist(_d.numpy(), bins=90, range=(-2.05, 1.05), color=PAL["blue"])
    for _v in _vals:
        _axs[0].axvline(float(_v), color="#999999", linewidth=0.8, linestyle=":")
    titled(_axs[0], "Rozkład miękkiej wartości d̃ (linie = punkty siatki)", "d̃ = Σ pᵢ dᵢ", "liczba próbek")
    _cols = [PAL["blue"], PAL["orange"], PAL["aqua"], PAL["yellow"]]
    for _k in range(4):
        _axs[1].bar(torch.arange(4) + (_k - 1.5) * 0.2, _p[_k], width=0.18, color=_cols[_k], label=f"próbka {_k + 1}")
    _axs[1].set_xticks(range(4), [f"{int(v):+d}" for v in _vals])
    _axs[1].set_ylim(0, 1.02)
    titled(_axs[1], "Cztery próbki wektora p", "kandydat d", "pᵢ")
    _axs[1].legend(frameon=False, fontsize=8, ncols=2)
    mo.vstack([
        _fig,
        mo.md(
            f"Przy κ = {gm_kappa.value:.1f}, τ = {gm_tau.value:.2f}: **{100 * _onehot:.0f}%** próbek jest prawie one-hot "
            f"(max pᵢ > 0,99), a **{100 * _agree:.0f}%** wskazuje tego samego kandydata co argmax logitów. "
            "Spróbuj: (1) τ → 0,05 przy małym κ — próbki dyskretne, ale losowe; (2) duże κ przy τ = 2 — "
            "próbki zgodne, ale rozmyte; (3) oba naraz — koniec treningu GSQ."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Trzy uwagi, które w pracy są rozsiane po dodatkach.**

    1. *Po co szum, skoro można wyżarzać zwykły softmax?* Deterministyczna relaksacja szybko koncentruje
       się na wczesnych wyborach i daje słaby gradient, żeby je zrewidować. Szum sprawia, że alternatywy
       są próbkowane przez cały trening (dodatek L.4 — odtworzymy tę ablację w sekcji 4).
    2. *Czy to musi być szum Gumbela?* Nie. Szum gaussowski, logistyczny i jednostajny o tej samej
       wariancji $\pi^2/6$ działają tak samo (dodatek L.5). Gumbel ma po prostu dokładną interpretację
       próbkowania kategorycznego.
    3. *κ, τ i amplituda szumu to tylko dwa stopnie swobody.* Dla $p_i \propto \exp((\kappa\ell_i + c\,g_i)/\tau)$
       zamiana $(\kappa,\tau,c) \to (\kappa/c,\ \tau/c,\ 1)$ niczego nie zmienia.

    **Przypadek binarny.** Gdy $|\mathcal{D}|=2$, wystarczy jeden logit $\ell$ (drugi kandydat dostaje $-\ell$).
    Różnica dwóch zmiennych Gumbela ma rozkład logistyczny, więc

    $$p_+ = \sigma\!\Big(\frac{2\kappa\ell + g_+ - g_-}{\tau}\Big), \qquad g_+ - g_- \sim \mathrm{Logistic}(0,1) = \log\frac{u}{1-u}.$$

    To o połowę mniej parametrów — istotne, bo logity zajmują podczas treningu 2–5× więcej pamięci niż same wagi.

    ## 1.5 Trzy warianty GSQ

    ### Ternarny (1,58 bita): maska × znak (algorytm 2)

    $$\mathcal{C}_\text{ternary} = \{\bar w = s\cdot m\odot b;\ \ m\in\{0,1\}^d,\ b\in\{-1,1\}^d\}$$

    Zamiast jednego wyboru spośród trzech wartości — **dwie decyzje binarne** na wagę: maska $m_i$
    (zero czy nie) i znak $b_i$. Każda to binarny Gumbel-Softmax z jednym logitem:
    $\tilde m_i = \sigma((2\kappa\ell^{(m)}_i + \text{szum})/\tau)$, $\tilde b_i = 2\sigma((2\kappa\ell^{(b)}_i + \text{szum})/\tau) - 1$,
    a po treningu $\hat m_i = \mathbb{1}[\ell^{(m)}_i \ge 0]$, $\hat b_i = \mathrm{sign}(\ell^{(b)}_i)$.

    ### 2 bity: pełna relaksacja po siatce

    $\mathcal{G}_2=\{-2,-1,0,1\}$, 4 logity na wagę, razem $4d$ logitów + skale. Siatka jest niesymetryczna
    (sięga do $-2$, ale tylko do $+1$) — dlatego **skala może być ujemna**: grupa sama wybiera, po której
    stronie chce mieć dodatkowy poziom.

    ### 3 bity i więcej: lokalne przesunięcia

    Pełna relaksacja kosztowałaby $2^b$ logitów na wagę. Obserwacja z dodatku L.3: po treningu z pełną
    8-kierunkową relaksacją **84,6% wag zostaje na punkcie startowym, 15,4% przesuwa się o 1 oczko,
    0,008% o 2**. Więc zamiast wybierać punkt siatki, uczymy się *przesunięcia* względem inicjalizacji:

    $$q_i = (\mathcal{G}_b)_{\mathrm{clip}(j_i^0 + \delta_i,\,1,\,2^b)}, \qquad \delta_i \in \{-2,-1,0,1,2\}$$

    — zawsze 5 logitów, niezależnie od $b$. (Kod referencyjny zamiast `clip` maskuje przesunięcia
    wychodzące poza siatkę logitem $-10^9$; efekt ten sam, a nie ma dwóch kandydatów o tej samej wartości.)

    ## 1.6 Inicjalizacja: prior „gaussowski” wokół GPTQ

    Losowe logity nie działają (tabela 17: 36% vs 65% średniej trafności). GSQ startuje z rozwiązania
    GPTQ (lub RTN — prawie równie dobrze) i koduje je w logitach tak, żeby **bliższe punkty siatki były
    bardziej prawdopodobne niż dalsze** (dodatek A, równanie 4):

    $$\ell_{i,k} = \sigma_\text{init}\Big(\epsilon_{i,k} + \alpha\cdot\underbrace{\big[-\tfrac12 (c_k - \mu_i)^2 - \text{średnia}_k\big]}_{\text{prior po odległości}}\Big), \qquad \epsilon\sim\mathcal{N}(0,1),$$

    gdzie $\mu_i$ to wartość wybrana przez GPTQ (2 bity) albo $0$ (przesunięcia). Domyślnie
    $\alpha = 6$ (siła priora), $\sigma_\text{init} = 0{,}01$. Ten szczegół jest ważniejszy, niż wygląda:
    naiwne „podbij logit wybranego kandydata” daje ponad 2× gorszy błąd rekonstrukcji i 26% zamiast 44% na ARC-C (tabele 18–19).

    Zobacz, jakie *prawdopodobieństwa startowe* z tego wynikają — to, co widzi softmax, to $\kappa\ell$,
    czyli wykładnik $\kappa\,\sigma_\text{init}\,\alpha \cdot (-\tfrac12 \Delta^2)$:
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    init_alpha = mo.ui.slider(0.0, 12.0, 0.5, value=6.0, label="siła priora α", show_value=True)
    init_sigma = mo.ui.slider(0.002, 0.05, 0.002, value=0.01, label="σ_init", show_value=True)
    init_kappa = mo.ui.slider(10, 500, 10, value=100, label="κ (na starcie 100)", show_value=True)
    init_q = mo.ui.dropdown({"-2": -2.0, "-1": -1.0, "0": 0.0, "+1": 1.0}, value="0", label="punkt wybrany przez GPTQ")
    mo.hstack([init_alpha, init_sigma, init_kappa, init_q], justify="start", gap=1.5, wrap=True)
    return init_alpha, init_kappa, init_q, init_sigma


@app.cell(hide_code=True)
def _(F, PAL, init_alpha, init_kappa, init_q, init_sigma, mo, new_fig, titled, torch):
    _vals = torch.tensor([-2.0, -1.0, 0.0, 1.0])
    _prior = -0.5 * (init_q.value - _vals) ** 2
    _prior = _prior - _prior.mean()
    _g = torch.Generator().manual_seed(0)
    _eps = torch.randn(3000, 4, generator=_g)
    _logits = init_sigma.value * (_eps + init_alpha.value * _prior)          # 3000 różnych wag o tym samym q
    _probs = F.softmax(init_kappa.value * _logits, -1)                       # prawd. kategoryczne (bez szumu Gumbela)
    _mean = _probs.mean(0)
    _lo, _hi = _probs.quantile(0.1, dim=0), _probs.quantile(0.9, dim=0)
    _stay = (_logits.argmax(-1) == _prior.argmax()).float().mean().item()

    _fig, _ax = new_fig(w=5.6, h=3.0)
    _ax.bar(range(4), _mean, color=PAL["blue"], width=0.55)
    _ax.vlines(range(4), _lo, _hi, color=PAL["ink"], linewidth=1.4)
    _ax.set_xticks(range(4), [f"{int(v):+d}" for v in _vals])
    _ax.set_ylim(0, 1.02)
    titled(_ax, "Startowe softmax(κℓ): średnia i decyle 10–90% po wagach", "kandydat", "prawdopodobieństwo")
    mo.hstack([_fig, mo.md(
        f"""
        Iloczyn **κ·σ·α = {init_kappa.value * init_sigma.value * init_alpha.value:.1f}** — sąsiad o 1 oczko
        dostaje czynnik $e^{{-\\kappa\\sigma\\alpha/2}}$ ≈ {torch.exp(torch.tensor(-init_kappa.value * init_sigma.value * init_alpha.value / 2)).item():.3f}.
        Szum inicjalizacji ma w przestrzeni $\\kappa\\ell$ odchylenie **κ·σ = {init_kappa.value * init_sigma.value:.1f}**
        (przy domyślnych wartościach ≈ 1, czyli tyle co szum Gumbela).

        Argmax logitów zgadza się z GPTQ dla **{100 * _stay:.1f}%** wag — trening zaczyna się (prawie)
        dokładnie w rozwiązaniu GPTQ, ale sąsiednie punkty mają niezerową szansę bycia wypróbowanymi.

        α = 0 → czysty szum (inicjalizacja losowa). Bardzo duże α → rozkład one-hot, brak eksploracji
        i — jak zaraz zobaczymy — brak gradientu.
        """)], widths=[1, 1], gap=1.5)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.7 Pułapka: zanikające gradienty i dlaczego Lion, a nie AdamW

    Wyżarzanie ma cenę. Gdy próbka robi się prawie one-hot, jakobian softmaxu znika. Lemat B.1 z pracy:
    jeśli $\Delta$ to przewaga najlepszego logitu nad drugim, $y=\mathrm{softmax}(a/\tau)$ i
    $\lVert\nabla_y L\rVert_1\le G$, to

    $$\lVert\nabla_a L\rVert_\infty \ \le\ \frac{G}{\tau}\,(1-y_{i^\star}) \ \le\ \frac{(K-1)\,G}{\tau}\, e^{-\Delta/\tau}.$$

    Gradient względem logitów gaśnie **wykładniczo** w $\Delta/\tau$ — a GSQ celowo zwiększa $\Delta$
    (rosnące κ) i zmniejsza τ.

    Dla AdamW to problem: krok to $\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$, więc gdy $|g| \ll \epsilon = 10^{-8}$,
    krok maleje proporcjonalnie do gradientu i logity zamierają, zanim zdecydują się na konkretny punkt.
    **Lion** (Chen i in., 2023) używa tylko *znaku* wygładzonego gradientu:

    $$\ell \leftarrow \ell\,(1-\eta\lambda) - \eta\cdot\mathrm{sign}\big(\beta_1 m + (1-\beta_1) g\big), \qquad m \leftarrow \beta_2 m + (1-\beta_2) g,$$

    więc krok ma stałą długość $\eta$ niezależnie od tego, czy gradient ma rząd $10^{-3}$, czy $10^{-30}$
    (dopóki nie jest dokładnie zerem). W pracy: Lion 65,5% vs AdamW 61,8% średniej trafności (tabela 5).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    vg_delta = mo.ui.slider(0.1, 10.0, 0.1, value=3.0, label="przewaga logitu Δ (po przemnożeniu przez κ)", show_value=True)
    vg_eps = mo.ui.slider(-12, -4, 1, value=-8, label="log₁₀ ε w AdamW", show_value=True)
    mo.hstack([vg_delta, vg_eps], justify="start", gap=2)
    return vg_delta, vg_eps


@app.cell(hide_code=True)
def _(PAL, new_fig, np, titled, vg_delta, vg_eps):
    _tau = np.linspace(0.05, 2.0, 300)
    _fig, _axs = new_fig(ncols=2, w=9.4, h=3.1)
    _bound = 3.0 / _tau * np.exp(-vg_delta.value / _tau)
    _axs[0].semilogy(_tau, np.maximum(_bound, 1e-45), color=PAL["blue"], linewidth=2)
    _axs[0].invert_xaxis()
    _axs[0].set_ylim(1e-40, 10)
    titled(_axs[0], f"Górne ograniczenie |∂L/∂a| (K = 4, G = 1, Δ = {vg_delta.value:.1f})", "temperatura τ (trening idzie w prawo: 2 → 0,05)", "ograniczenie gradientu")

    _gmag = np.logspace(-20, 0, 300)
    _eps = 10.0 ** vg_eps.value
    _axs[1].loglog(_gmag, _gmag / (_gmag + _eps), color=PAL["orange"], linewidth=2, label="AdamW: |g| / (|g| + ε)")
    _axs[1].loglog(_gmag, np.ones_like(_gmag), color=PAL["blue"], linewidth=2, label="Lion: |sign(g)| = 1")
    _axs[1].set_ylim(1e-13, 10)
    titled(_axs[1], "Długość kroku / η przy stałym gradiencie", "wielkość gradientu |g|", "krok względny")
    _axs[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pozostałe elementy przepisu z pracy (tabela 8) i ich odpowiedniki w kodzie referencyjnym:

    | symbol w pracy | znaczenie | wartość domyślna | nazwa w repozytorium |
    |---|---|---|---|
    | $\tau$ | temperatura | liniowo $2 \to 0{,}05$ | `quantization.temperature` |
    | $\kappa$ | skala logitów | liniowo $100 \to 500$ | `quantization.scale` |
    | $\alpha$ | siła priora inicjalizacji | 6 (ternarna: 3) | `quantization.strength` |
    | $\sigma_\text{init}$ | skala logitów na starcie | 0,01 | `quantization.std` |
    | $s$ | skale grup (uczone!) | z GPTQ, grupa 128 | `scales`, `groupsize` |
    | — | lr logitów / skal | $10^{-4}$ / $5\cdot10^{-5}$, kosinus do 10% | `lr1`, `lr2` |
    | — | Lion: $\beta$, *weight decay* logitów | (0,9; 0,95), 1,0 | `lion_betas`, `weight_decay` |
    | — | dane | 4096 sekwencji × 4096 tokenów, 20 epok | `data.*`, `num_epochs` |

    Dwa szczegóły wykonawcze:

    * **Akumulacja gradientów** ma tu dodatkową rolę: szum Gumbela jest losowany od nowa przy każdym
      przejściu w przód, więc uśrednianie po mikro-batchach zmniejsza wariancję estymatora gradientu.
    * **Kolejność w bloku transformera** (dodatek C): najpierw `q_proj`/`k_proj` osobno ze stratą
      liniową, potem `v_proj`+`o_proj` razem ze stratą wyjścia atencji, na końcu warstwy MLP ze stratą
      wyjścia całego bloku. Optymalizacja „wszystko naraz” daje 62,0%, etapowa — 65,5% (tabela 16).
      Gotowy blok jest zamrażany, a kolejne bloki dostają wejścia z już skwantyzowanego prefiksu.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 2. Minimalna implementacja

    Budujemy wszystko od zera na jednej zabawkowej warstwie liniowej. Kod jest celowo bliski
    repozytorium referencyjnemu (te same nazwy pojęć, te same wzory inicjalizacji i harmonogramy),
    ale bez otoczki: bez rozproszonego treningu, bez `bfloat16`, bez ręcznie pisanego `backward`.

    ## 2.1 Zabawkowa warstwa i dane kalibracyjne

    Żeby problem był ciekawy, wejścia muszą być **skorelowane** (jak prawdziwe aktywacje): losujemy je z
    niskowymiarowej podprzestrzeni z dodatkiem szumu. Miarą jakości jest względny błąd wyjścia na
    *osobnym* zbiorze walidacyjnym:

    $$\mathrm{err}(\hat W) = \frac{\lVert X_\text{val}\hat W^\top - X_\text{val}W^\top\rVert_F^2}{\lVert X_\text{val}W^\top\rVert_F^2}.$$
    """)
    return


@app.cell
def _(math, torch):
    def make_problem(n_out=32, n_in=64, n_cal=512, rank=12, noise=0.15, seed=0):
        """Warstwa liniowa W (n_out × n_in) + skorelowane wejścia kalibracyjne i walidacyjne."""
        g = torch.Generator().manual_seed(seed)
        A = torch.randn(rank, n_in, generator=g) / math.sqrt(rank)

        def sample(n):  # wejścia = niskowymiarowy sygnał + szum izotropowy
            return torch.randn(n, rank, generator=g) @ A + noise * torch.randn(n, n_in, generator=g)

        X, X_val = sample(n_cal), sample(2048)
        W = torch.randn(n_out, n_in, generator=g) * (1 + 0.5 * torch.randn(n_out, 1, generator=g).abs())
        return W, X, X_val

    def rel_err(W, W_hat, X):
        """Względny błąd wyjścia warstwy: ||X Ŵᵀ − X Wᵀ||² / ||X Wᵀ||²."""
        return (((W_hat - W) @ X.T) ** 2).sum().item() / ((W @ X.T) ** 2).sum().item()

    def grid_range(bits):
        """Zakres całkowitoliczbowej siatki: 'ternary' → {-1,0,1}; b bitów → {-2^(b-1), …, 2^(b-1)-1}."""
        if bits == "ternary":
            return -1, 1
        return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1

    def expand(scales, group):
        """Skale grup (wiersze × grupy) → skala dla każdej wagi (wiersze × kolumny)."""
        return scales.repeat_interleave(group, dim=1)

    GROUP = 16  # rozmiar grupy (w pracy 128; tu warstwa ma tylko 64 kolumny)
    W, X, X_val = make_problem()
    return GROUP, W, X, X_val, expand, grid_range, make_problem, rel_err


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.2 Metody bazowe: RTN i GPTQ

    **RTN** (*round-to-nearest*): dla każdej grupy szukamy skali minimalizującej błąd wag
    (przeszukiwanie współczynnika „ściśnięcia” zakresu, z dopuszczeniem skali ujemnej — tak jak
    `Quantizer.find_params(mse=True)` w repozytorium), a potem zaokrąglamy każdą wagę osobno.

    **GPTQ** (Frantar i in., 2022) używa tych samych skal, ale zaokrągla **kolumna po kolumnie**
    i po każdej kolumnie *poprawia jeszcze nieskwantyzowane kolumny*, żeby skompensować popełniony
    błąd — dokładnie to, co w demie 2D z sekcji 1.2, tylko zachłannie. Wzór na poprawkę pochodzi z
    odwrotności hesjanu $H^{-1}$ (w praktyce z jej rozkładu Choleskiego).
    """)
    return


@app.cell
def _(expand, grid_range, torch):
    def to_grid(x, scale, bits):
        lo, hi = grid_range(bits)
        return torch.clamp(torch.round(x / scale), lo, hi)

    def find_scales(W, bits, group, n_grid=100, max_shrink=0.8):
        """Skala na (wiersz, grupę): przeszukiwanie ściśnięcia zakresu pod kątem błędu wag."""
        lo, hi = grid_range(bits)
        Wg = W.reshape(W.shape[0], -1, group)
        xmax = Wg.abs().amax(-1)
        best_err = torch.full_like(xmax, float("inf"))
        best = torch.zeros_like(xmax)
        for i in range(int(max_shrink * n_grid)):
            s0 = (1 - i / n_grid) * 2 * xmax / (hi - lo)
            for sign in (1.0, -1.0):                      # ujemna skala = lustrzane odbicie siatki
                s = (sign * s0).unsqueeze(-1)
                err = (to_grid(Wg, s, bits) * s - Wg).abs().pow(2.4).sum(-1)
                better = err < best_err
                best_err[better], best[better] = err[better], (sign * s0)[better]
        return best

    def rtn(W, bits, group):
        """Zwraca całkowitoliczbowe przypisania Q i skale grup."""
        scales = find_scales(W, bits, group)
        return to_grid(W, expand(scales, group), bits), scales

    def gptq(W, X, bits, group, percdamp=0.01):
        """GPTQ: zachłanne zaokrąglanie kolumn z kompensacją błędu przez H⁻¹."""
        scales = find_scales(W, bits, group)
        S = expand(scales, group)
        H = 2 * X.T @ X / X.shape[0]
        H = H + percdamp * H.diag().mean() * torch.eye(H.shape[0])        # tłumienie dla stabilności
        Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
        W, Q = W.clone(), torch.zeros_like(W)
        for j in range(W.shape[1]):
            Q[:, j] = to_grid(W[:, j], S[:, j], bits)                      # zaokrąglij kolumnę j
            err = (W[:, j] - Q[:, j] * S[:, j]) / Hinv[j, j]
            W[:, j:] -= err[:, None] * Hinv[j, j:][None, :]                # rozprowadź błąd na kolumny > j
        return Q, scales

    return gptq, rtn


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.3 Optymalizator Lion w 15 liniach

    Znak wygładzonego gradientu + *weight decay* oddzielony od gradientu. Zwróć uwagę na kolejność:
    kierunek kroku używa interpolacji z $\beta_1$, a pęd jest aktualizowany z $\beta_2$.
    """)
    return


@app.cell
def _(torch):
    class Lion(torch.optim.Optimizer):
        def __init__(self, params, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.0):
            super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    m = self.state[p].setdefault("m", torch.zeros_like(p))
                    p.mul_(1 - group["lr"] * group["weight_decay"])               # decay logitów
                    p.add_(torch.sign(beta1 * m + (1 - beta1) * p.grad), alpha=-group["lr"])
                    m.mul_(beta2).add_(p.grad, alpha=1 - beta2)

    return (Lion,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.4 Kwantyzator GSQ

    Serce metody. Jedna klasa obsługuje oba warianty z siatką:

    * `mode="full"` — kandydaci to punkty siatki (2 bity: 4 logity na wagę),
    * `mode="shift"` — kandydaci to przesunięcia $\{-2,\dots,2\}$ względem inicjalizacji (≥ 3 bity: 5 logitów).

    Argument `relax` przełącza estymator (przyda się w eksperymentach): właściwy Gumbel-Softmax,
    deterministyczny softmax, albo warianty z twardym argmaxem i estymatorem *straight-through* (STE).
    Druga klasa to wariant ternarny maska × znak.
    """)
    return


@app.cell
def _(F, expand, grid_range, torch):
    def gumbel_noise(like):
        u = torch.rand_like(like)
        return -torch.log(-torch.log(u + 1e-8) + 1e-8)

    def logistic_noise(like):                       # różnica dwóch Gumbeli
        return torch.logit(torch.rand_like(like), eps=1e-8)

    class GSQGrid(torch.nn.Module):
        """GSQ dla siatki całkowitoliczbowej: pełna relaksacja (2 bity) lub lokalne przesunięcia (≥ 3 bity)."""

        def __init__(self, Q0, scales, group, bits, mode="full", alpha=6.0, sigma=0.01, logit_init="gauss"):
            super().__init__()
            lo, hi = grid_range(bits)
            self.group, self.mode = group, mode
            if mode == "full":
                self.values = torch.arange(lo, hi + 1).float()            # kandydaci = punkty siatki
                self.base = torch.zeros_like(Q0)
                mu = Q0                                                    # prior wycentrowany na wyborze GPTQ
            else:
                self.values = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])   # kandydaci = przesunięcia indeksu
                self.base = Q0.clone()
                mu = torch.zeros_like(Q0)                                  # prior wycentrowany na „zostań”
            cand = self.base[None] + self.values.view(-1, 1, 1)
            self.valid = (cand >= lo) & (cand <= hi)                       # nie wychodź poza siatkę

            dist = mu[None] - self.values.view(-1, 1, 1)
            if logit_init == "gauss":
                prior = -0.5 * dist**2                                     # dodatek A: prior po odległości
            else:
                prior = (dist == 0).float()                                # „naiwny”: podbij tylko wybrany punkt
            prior = prior - (prior * self.valid).sum(0, keepdim=True) / self.valid.sum(0, keepdim=True)
            self.logits = torch.nn.Parameter(sigma * (torch.randn_like(prior) + alpha * prior))   # równanie (4)
            self.scales = torch.nn.Parameter(scales.clone())

        def probs(self, tau, kappa, relax="gumbel-softmax"):
            z = kappa * self.logits.masked_fill(~self.valid, -1e9)
            if relax.startswith("gumbel"):
                z = z + gumbel_noise(z)
            p = F.softmax(z / tau, dim=0)
            if relax.endswith("ste"):                                      # przód: one-hot, tył: gradient softmaxu
                hard = F.one_hot(p.argmax(0), len(self.values)).permute(2, 0, 1).float()
                p = hard + p - p.detach()
            return p

        def forward(self, tau, kappa, relax="gumbel-softmax"):
            p = self.probs(tau, kappa, relax)
            q_soft = self.base + (p * self.values.view(-1, 1, 1)).sum(0)   # d̃ = Σ pᵢ dᵢ
            return q_soft * expand(self.scales, self.group)

        @torch.no_grad()
        def hard_q(self):
            """Wdrożenie: bez szumu, argmax logitów."""
            idx = self.logits.masked_fill(~self.valid, -1e9).argmax(0)
            return self.base + self.values[idx]

        @torch.no_grad()
        def hard_weights(self):
            return self.hard_q() * expand(self.scales, self.group)

    class GSQTernary(torch.nn.Module):
        """Ternarny GSQ (algorytm 2): ŵ = s · maska · znak, dwa binarne Gumbel-Softmaxy na wagę."""

        def __init__(self, Q0, scales, group, alpha=3.0, sigma=0.01, **_):
            super().__init__()
            self.group = group
            self.mask_logits = torch.nn.Parameter(sigma * (torch.randn_like(Q0) + alpha * (2 * Q0.abs() - 1)))  # równ. (3)
            self.sign_logits = torch.nn.Parameter(sigma * (torch.randn_like(Q0) + alpha * torch.sign(Q0)))
            self.scales = torch.nn.Parameter(scales.clone())

        def forward(self, tau, kappa, relax="gumbel-softmax"):
            n_m = logistic_noise(self.mask_logits) if relax.startswith("gumbel") else 0.0
            n_s = logistic_noise(self.sign_logits) if relax.startswith("gumbel") else 0.0
            mask = torch.sigmoid((2 * kappa * self.mask_logits + n_m) / tau)
            sign = 2 * torch.sigmoid((2 * kappa * self.sign_logits + n_s) / tau) - 1
            return mask * sign * expand(self.scales, self.group)

        @torch.no_grad()
        def hard_q(self):
            return (self.mask_logits > 0).float() * torch.sign(self.sign_logits)

        @torch.no_grad()
        def hard_weights(self):
            return self.hard_q() * expand(self.scales, self.group)

    return GSQGrid, GSQTernary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Dygresja: po co repozytorium pisze `backward` ręcznie?

    My polegamy na autogradzie. Kod referencyjny implementuje `torch.autograd.Function` z własnym
    `backward`, bo przy miliardach logitów nie chce trzymać w pamięci grafu obliczeń (szumu, softmaxu,
    mieszanki). Zamiast tego zapamiętuje **stan generatora liczb losowych** i w przejściu wstecz
    *odtwarza ten sam szum*, przelicza softmax i stosuje wzór analityczny:

    $$\frac{\partial L}{\partial \ell_k} = \frac{\kappa}{\tau}\; p_k\Big(g_k - \sum_j p_j g_j\Big), \qquad g_k = \frac{\partial L}{\partial \hat w}\cdot s \cdot d_k .$$

    Sprawdźmy, że ten wzór daje to samo co autograd:
    """)
    return


@app.cell
def _(F, mo, torch):
    _g = torch.Generator().manual_seed(0)
    _logits = (0.05 * torch.randn(4, 6, 8, generator=_g)).requires_grad_()
    _values, _s, _tau, _kappa = torch.tensor([-2.0, -1.0, 0.0, 1.0]), 0.7, 0.5, 100.0
    _u = torch.rand(4, 6, 8, generator=_g)
    _noise = -torch.log(-torch.log(_u + 1e-8) + 1e-8)
    _grad_out = torch.randn(6, 8, generator=_g)                      # udawane ∂L/∂ŵ

    # autograd
    _p = F.softmax((_kappa * _logits + _noise) / _tau, dim=0)
    _w_soft = (_p * _values.view(4, 1, 1)).sum(0) * _s
    (_auto,) = torch.autograd.grad((_w_soft * _grad_out).sum(), _logits)

    # wzór z repozytorium (GumbelSoftmaxFunction.backward)
    with torch.no_grad():
        _gq = (_grad_out * _s).unsqueeze(0) * _values.view(4, 1, 1)
        _manual = _p * (_gq - (_gq * _p).sum(0, keepdim=True)) * _kappa / _tau

    mo.md(f"Maksymalna różnica autograd vs wzór ręczny: **{(_auto - _manual).abs().max().item():.2e}** "
          f"(przy gradientach rzędu {_auto.abs().mean().item():.2f}) — zgodne co do błędu zaokrągleń.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.5 Pętla treningowa

    Dokładnie to, co robi `QuantizationTrainer.train_layer`: liniowe wyżarzanie $\tau$ i $\kappa$ po
    krokach, kosinusowy spadek lr do 10%, dwa zestawy parametrów (logity z *weight decay*, skale bez),
    strata = błąd średniokwadratowy wyjść. Funkcję straty można podmienić argumentem `loss_fn` —
    wrócimy do tego w eksperymentach.
    """)
    return


@app.cell
def _(F, GSQGrid, GSQTernary, Lion, math, rel_err, time, torch):
    def output_mse(W_soft, W, X):
        """Domyślna strata GSQ: błąd wyjścia warstwy na danych kalibracyjnych."""
        return F.mse_loss(X @ W_soft.T, X @ W.T)

    def train_gsq(W, X, Q0, scales0, group, bits, *, steps=400, lr=2e-3, lr_scale=None,
                  tau=(2.0, 0.05), kappa=(100.0, 500.0), alpha=6.0, sigma=0.01, weight_decay=1.0,
                  relax="gumbel-softmax", logit_init="gauss", loss_fn=output_mse, optimizer="lion",
                  accum=1, seed=0, X_val=None, log_every=10):
        torch.manual_seed(seed)
        if bits == "ternary":
            qz = GSQTernary(Q0, scales0, group, alpha=alpha, sigma=sigma)
        else:
            qz = GSQGrid(Q0, scales0, group, bits, mode="full" if bits <= 2 else "shift",
                         alpha=alpha, sigma=sigma, logit_init=logit_init)
        lr_scale = lr / 2 if lr_scale is None else lr_scale
        logit_params = [p for n, p in qz.named_parameters() if n != "scales"]
        groups = [dict(params=logit_params, lr=lr, weight_decay=weight_decay),
                  dict(params=[qz.scales], lr=lr_scale, weight_decay=0.0)]
        opt = Lion(groups) if optimizer == "lion" else torch.optim.AdamW(groups, betas=(0.9, 0.95))
        X_val = X if X_val is None else X_val
        norm = output_mse(torch.zeros_like(W), W, X).item()
        hist = {k: [] for k in ("step", "tau", "kappa", "soft", "hard", "changed", "probs")}
        t0 = time.perf_counter()
        for step in range(steps):
            f = step / max(1, steps - 1)
            tau_t = tau[0] + (tau[1] - tau[0]) * f                     # temperatura: w dół
            kappa_t = kappa[0] + (kappa[1] - kappa[0]) * f             # skala logitów: w górę
            decay = 0.1 + 0.45 * (1 + math.cos(math.pi * f))           # kosinus do 10% lr
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = lr * decay, lr_scale * decay

            opt.zero_grad()
            for _ in range(accum):                                     # każda akumulacja = nowy szum Gumbela
                loss = loss_fn(qz(tau_t, kappa_t, relax), W, X) / accum
                loss.backward()
            opt.step()

            if step % log_every == 0 or step == steps - 1:
                hist["step"].append(step)
                hist["tau"].append(tau_t)
                hist["kappa"].append(kappa_t)
                hist["soft"].append(output_mse(qz(tau_t, kappa_t, relax).detach(), W, X).item() / norm)
                hist["hard"].append(rel_err(W, qz.hard_weights(), X_val))
                hist["changed"].append((qz.hard_q() != Q0).float().mean().item())
                if bits != "ternary":
                    with torch.no_grad():
                        hist["probs"].append(torch.softmax(kappa_t * qz.logits.masked_fill(~qz.valid, -1e9), 0))
        hist["seconds"] = time.perf_counter() - t0
        return qz, hist

    return output_mse, train_gsq


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 3. Interaktywne laboratorium

    Wybierz precyzję, inicjalizację i harmonogramy — GSQ trenuje się od nowa przy każdej zmianie
    (ok. sekundy). Wartości domyślne odpowiadają pracy, poza liczbą kroków i lr: praca robi tysiące
    kroków z lr = 10⁻⁴, my kilkaset z lr = 2·10⁻³ (Lion robi kroki stałej długości, więc „budżet ruchu”
    logitów to w przybliżeniu lr × liczba kroków).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    lab_bits = mo.ui.dropdown({"ternarna (1,58 bita)": "ternary", "2 bity": 2, "3 bity": 3, "4 bity": 4},
                              value="2 bity", label="precyzja")
    lab_init = mo.ui.dropdown({"GPTQ": "gptq", "RTN": "rtn", "losowa": "random"}, value="GPTQ", label="przypisania startowe")
    lab_steps = mo.ui.slider(50, 1500, 50, value=400, label="kroki", show_value=True)
    lab_lr = mo.ui.slider(-4.0, -2.0, 0.1, value=-2.7, label="log₁₀ lr logitów", show_value=True)
    lab_tau = mo.ui.range_slider(0.02, 4.0, 0.01, value=(0.05, 2.0), label="τ: koniec ↔ start", show_value=True)
    lab_kappa = mo.ui.range_slider(5, 1000, 5, value=(100, 500), label="κ: start ↔ koniec", show_value=True)
    lab_alpha = mo.ui.slider(0.0, 12.0, 0.5, value=6.0, label="siła priora α", show_value=True)
    lab_seed = mo.ui.slider(0, 9, 1, value=0, label="ziarno", show_value=True)
    mo.vstack([
        mo.hstack([lab_bits, lab_init, lab_steps, lab_lr], justify="start", gap=1.5, wrap=True),
        mo.hstack([lab_tau, lab_kappa, lab_alpha, lab_seed], justify="start", gap=1.5, wrap=True),
    ])
    return lab_alpha, lab_bits, lab_init, lab_kappa, lab_lr, lab_seed, lab_steps, lab_tau


@app.cell
def _(GROUP, W, X, X_val, expand, gptq, grid_range, lab_alpha, lab_bits, lab_init, lab_kappa,
      lab_lr, lab_seed, lab_steps, lab_tau, rel_err, rtn, torch, train_gsq):
    # Metody bazowe dla wybranej precyzji
    lab_Q_rtn, lab_s_rtn = rtn(W, lab_bits.value, GROUP)
    lab_Q_gptq, lab_s_gptq = gptq(W, X, lab_bits.value, GROUP)
    lab_err_rtn = rel_err(W, lab_Q_rtn * expand(lab_s_rtn, GROUP), X_val)
    lab_err_gptq = rel_err(W, lab_Q_gptq * expand(lab_s_gptq, GROUP), X_val)

    # Przypisania startowe dla GSQ
    if lab_init.value == "gptq":
        lab_Q0, lab_s0 = lab_Q_gptq, lab_s_gptq
    elif lab_init.value == "rtn":
        lab_Q0, lab_s0 = lab_Q_rtn, lab_s_rtn
    else:
        _lo, _hi = grid_range(lab_bits.value)
        _g = torch.Generator().manual_seed(lab_seed.value)
        lab_Q0, lab_s0 = torch.randint(_lo, _hi + 1, W.shape, generator=_g).float(), lab_s_rtn

    lab_qz, lab_hist = train_gsq(
        W, X, lab_Q0, lab_s0, GROUP, lab_bits.value,
        steps=lab_steps.value, lr=10 ** lab_lr.value,
        tau=(lab_tau.value[1], lab_tau.value[0]), kappa=tuple(lab_kappa.value),
        alpha=lab_alpha.value, seed=lab_seed.value, X_val=X_val,
    )
    lab_err_gsq = rel_err(W, lab_qz.hard_weights(), X_val)
    return lab_Q0, lab_err_gptq, lab_err_gsq, lab_err_rtn, lab_hist, lab_qz


@app.cell(hide_code=True)
def _(C_GPTQ, C_GSQ, C_RTN, PAL, lab_Q0, lab_err_gptq, lab_err_gsq, lab_err_rtn, lab_hist, lab_qz, mo, new_fig, titled):
    _h = lab_hist
    _fig, _axs = new_fig(ncols=2, w=9.6, h=3.5)
    _ax = _axs[0]
    _ax.semilogy(_h["step"], _h["soft"], color="#9cc3f0", linewidth=1.4, label="GSQ: strata „miękka” (z szumem, kalibracja)")
    _ax.semilogy(_h["step"], _h["hard"], color=C_GSQ, linewidth=2.2, label="GSQ: błąd po twardym argmax (walidacja)")
    _ax.axhline(lab_err_rtn, color=C_RTN, linewidth=1.6, linestyle="--", label="RTN")
    _ax.axhline(lab_err_gptq, color=C_GPTQ, linewidth=1.6, linestyle="--", label="GPTQ")
    titled(_ax, "Względny błąd wyjścia warstwy", "krok treningu", "błąd (skala log)")
    _ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)

    _ax = _axs[1]
    _ax.plot(_h["step"], [100 * c for c in _h["changed"]], color=PAL["magenta"], linewidth=2)
    titled(_ax, "Wagi, których twarde przypisanie różni się od startowego", "krok treningu", "% wag")
    _ax.set_ylim(bottom=0)

    _moved = (lab_qz.hard_q() != lab_Q0).float().mean().item()
    mo.vstack([
        mo.hstack([
            mo.stat(f"{lab_err_rtn:.4f}", label="RTN", bordered=True),
            mo.stat(f"{lab_err_gptq:.4f}", label="GPTQ", bordered=True),
            mo.stat(f"{lab_err_gsq:.4f}", label="GSQ", caption=f"{lab_err_gptq / lab_err_gsq:.1f}× lepiej niż GPTQ" if lab_err_gsq < lab_err_gptq else "gorzej niż GPTQ", bordered=True),
            mo.stat(f"{100 * _moved:.1f}%", label="wag zmieniło punkt siatki", bordered=True),
            mo.stat(f"{_h['seconds']:.1f} s", label="czas treningu", bordered=True),
        ], justify="start", gap=1),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Jak czytać te wykresy.**

    * *Jasna linia* to strata, którą faktycznie minimalizujemy — liczona na miękkich, zaszumionych wagach.
      Na początku jest wysoka (wagi są „rozmazane” między punktami siatki), z czasem zbiega do ciemnej.
    * *Ciemna linia* to jedyne, co się liczy na końcu: błąd po wyrzuceniu szumu i wzięciu argmax.
      Zwróć uwagę, że **zaczyna powyżej linii GPTQ**, choć startujemy „z GPTQ”: szum inicjalizacji
      $\sigma_\text{init}\epsilon$ od razu przestawia argmax kilku procent wag (sekcja 1.6), a pierwsze kroki
      eksploracji jeszcze to pogłębiają. Dopiero potem błąd spada poniżej punktu startowego.
    * Prawy wykres: ile wag ma w danej chwili inny punkt siatki niż na starcie. W fazie eksploracji ta liczba
      rośnie, potem część wag wraca. Ostatecznie zmienia się tylko kilka–kilkanaście procent przypisań (reszta zysku
      pochodzi z dostrojenia skal do nowych przypisań) — GSQ nie wymyśla wag od nowa, tylko **poprawia zaokrąglenia**.

    **Spróbuj:** (1) przypisania startowe = losowa → GSQ sobie nie radzi (tabela 17); (2) κ: 5 → 50 —
    szum dominuje do końca, twardy błąd nie nadąża (tabela 24: najczulszy hiperparametr);
    (3) τ startowe 0,1 — brak fazy eksploracji; (4) α = 0 vs α = 12.
    """)
    return


@app.cell(hide_code=True)
def _(PAL, lab_Q0, lab_bits, lab_hist, lab_qz, mo, new_fig, titled, torch):
    _delta = (lab_qz.hard_q() - lab_Q0).flatten()
    _ks = torch.arange(-3, 4)
    _cnt = torch.stack([(_delta == k).float().mean() for k in _ks]) * 100
    _fig, _axs = new_fig(ncols=3, w=9.6, h=2.9)
    _axs[0].bar(_ks, _cnt, color=PAL["blue"], width=0.6)
    for _k, _c in zip(_ks.tolist(), _cnt.tolist()):
        if _c > 0:
            _axs[0].text(_k, _c + 1.5, f"{_c:.1f}%" if _c >= 0.1 else "<0,1%", ha="center", fontsize=7.5, color=PAL["ink"])
    _axs[0].set_ylim(0, 112)
    titled(_axs[0], "O ile oczek przesunęły się wagi", "Δ indeksu siatki względem startu", "% wag")
    _axs[1].plot(lab_hist["step"], lab_hist["tau"], color=PAL["orange"], linewidth=2)
    titled(_axs[1], "Temperatura τ", "krok", None)
    _axs[2].plot(lab_hist["step"], lab_hist["kappa"], color=PAL["green"], linewidth=2)
    titled(_axs[2], "Skala logitów κ", "krok", None)
    mo.vstack([
        _fig,
        mo.md("Lewy wykres to nasz odpowiednik tabeli 20 z pracy: prawie wszystkie ruchy to ±1 oczko. "
              "To uzasadnia parametryzację przez lokalne przesunięcia przy ≥ 3 bitach."
              + (" *(Wariant ternarny: przesunięcie o 2 to zmiana znaku.)*" if lab_bits.value == "ternary" else "")),
    ])
    return


@app.cell(hide_code=True)
def _(lab_Q0, lab_bits, lab_qz, mo, torch):
    # Wybór jednej wagi do prześledzenia: tylko te, które zmieniły przypisanie.
    _moved = torch.nonzero(lab_qz.hard_q() != lab_Q0)
    lab_moved = _moved if len(_moved) else torch.zeros(1, 2, dtype=torch.long)
    lab_pick = mo.ui.slider(0, len(lab_moved) - 1, 1, value=min(3, len(lab_moved) - 1),
                            label="którą ze zmienionych wag pokazać", show_value=True)
    lab_pick if lab_bits.value != "ternary" else mo.md("*Trajektorie prawdopodobieństw są rysowane dla wariantów z siatką (2–4 bity).*")
    return lab_moved, lab_pick


@app.cell(hide_code=True)
def _(PAL, lab_Q0, lab_bits, lab_hist, lab_moved, lab_pick, lab_qz, mo, new_fig, titled, torch):
    def _draw():
        if lab_bits.value == "ternary":
            return None
        r, c = lab_moved[lab_pick.value].tolist()
        traj = torch.stack([p[:, r, c] for p in lab_hist["probs"]])          # (czas, kandydaci)
        base = lab_qz.base[r, c].item()
        cols = [PAL["orange"], PAL["aqua"], PAL["blue"], PAL["magenta"], PAL["violet"]]
        fig, ax = new_fig(w=9.6, h=3.0)
        for k, v in enumerate(lab_qz.values.tolist()):
            if not lab_qz.valid[k, r, c]:
                continue
            q = int(base + v)
            ax.plot(lab_hist["step"], traj[:, k], color=cols[k % 5], linewidth=2, label=f"q = {q:+d}")
            if traj[-1, k] > 0.5:
                ax.text(lab_hist["step"][-1], traj[-1, k] - 0.09, f" q = {q:+d}", fontsize=8.5, color=PAL["ink"], ha="right")
        ax.set_ylim(-0.02, 1.05)
        titled(ax, f"Waga [{r}, {c}]: start q = {int(lab_Q0[r, c]):+d} → koniec q = {int(lab_qz.hard_q()[r, c]):+d}",
               "krok treningu", "softmax(κℓ) — prawd. kategoryczne")
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
        return mo.vstack([fig, mo.md(
            "Prawdopodobieństwo kategoryczne (bez szumu) każdego kandydata dla jednej wagi. Na początku prior "
            "faworyzuje punkt startowy; gradient straty stopniowo przenosi masę na sąsiada, a rosnące κ "
            "wyostrza rozkład, aż decyzja staje się jednoznaczna.")])

    _draw()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 4. Eksperymenty

    Każdy eksperyment to jedna widoczna komórka z kodem — zmień ją i zobacz, co się stanie.
    Wszystkie używają tej samej warstwy, 2 bitów (o ile nie napisano inaczej) i startu z GPTQ.
    """)
    return


@app.cell
def _(GROUP, W, X, X_val, expand, gptq, rel_err, rtn):
    # Wspólna baza dla eksperymentów: 2 bity
    exp_Q_rtn, exp_s_rtn = rtn(W, 2, GROUP)
    exp_Q_gptq, exp_s_gptq = gptq(W, X, 2, GROUP)
    exp_err_rtn = rel_err(W, exp_Q_rtn * expand(exp_s_rtn, GROUP), X_val)
    exp_err_gptq = rel_err(W, exp_Q_gptq * expand(exp_s_gptq, GROUP), X_val)
    EXP_STEPS = 400
    return EXP_STEPS, exp_Q_gptq, exp_Q_rtn, exp_err_gptq, exp_err_rtn, exp_s_gptq, exp_s_rtn


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.1 Zmień funkcję straty

    GSQ nie jest przywiązany do kwadratowej straty warstwy — może optymalizować dowolną różniczkowalną
    funkcję miękkich wag. Poniżej trzy warianty i miejsce na Twój własny:

    * `output_mse` — błąd wyjścia (domyślny),
    * `weight_mse` — błąd samych wag $\lVert\hat W - W\rVert^2$ (to, co niejawnie minimalizuje RTN),
    * `hessian_form` — $\lVert(\hat W - W)L\rVert_F^2$, gdzie $LL^\top = H$; matematycznie to samo co
      `output_mse`, ale bez przepuszczania danych (repozytorium używa tej postaci do `q_proj`/`k_proj`
      i do rozgrzewki wariantu ternarnego),
    * `my_loss` — **Twoja kolej**. Domyślnie: błąd wyjścia + kara za odejście od wag oryginalnych.

    Lion używa tylko znaku gradientu, więc skala straty nie ma znaczenia — nie trzeba stroić lr po podmianie.
    """)
    return


@app.cell
def _(EXP_STEPS, F, GROUP, W, X, X_val, exp_Q_gptq, exp_s_gptq, output_mse, rel_err, torch, train_gsq):
    _L = torch.linalg.cholesky(X.T @ X / X.shape[0] + 1e-6 * torch.eye(X.shape[1]))

    def weight_mse(W_soft, W, X):
        return F.mse_loss(W_soft, W)

    def hessian_form(W_soft, W, X):
        return (((W_soft - W) @ _L) ** 2).mean()

    def my_loss(W_soft, W, X):
        # ← ZMIEŃ MNIE. Pomysły: błąd L1 wyjścia, większa waga dla wybranych wierszy, kara L1 na wagi…
        return F.mse_loss(X @ W_soft.T, X @ W.T) + 0.02 * F.mse_loss(W_soft, W)

    loss_results = {}
    for _name, _fn in [("output_mse", output_mse), ("hessian_form", hessian_form),
                       ("weight_mse", weight_mse), ("my_loss", my_loss)]:
        _qz, _ = train_gsq(W, X, exp_Q_gptq, exp_s_gptq, GROUP, 2, steps=EXP_STEPS, loss_fn=_fn, X_val=X_val)
        _Wq = _qz.hard_weights()
        loss_results[_name] = (rel_err(W, _Wq, X_val), F.mse_loss(_Wq, W).item() / W.pow(2).mean().item())
    return (loss_results,)


@app.cell(hide_code=True)
def _(C_GPTQ, C_GSQ, C_RTN, GROUP, PAL, W, exp_Q_gptq, exp_Q_rtn, exp_err_gptq, exp_err_rtn, exp_s_gptq, exp_s_rtn, expand, loss_results, mo, new_fig, titled):
    _names = ["RTN", "GPTQ"] + [f"GSQ\n{k}" for k in loss_results]
    _wm = lambda Q, s: ((Q * expand(s, GROUP) - W) ** 2).mean().item() / W.pow(2).mean().item()
    _out = [exp_err_rtn, exp_err_gptq] + [v[0] for v in loss_results.values()]
    _wgt = [_wm(exp_Q_rtn, exp_s_rtn), _wm(exp_Q_gptq, exp_s_gptq)] + [v[1] for v in loss_results.values()]
    _cols = [C_RTN, C_GPTQ] + [C_GSQ] * len(loss_results)
    _fig, _axs = new_fig(ncols=2, w=9.6, h=3.3)
    for _ax, _vals, _t in ((_axs[0], _out, "Błąd WYJŚCIA (walidacja) — to nas obchodzi"),
                           (_axs[1], _wgt, "Błąd WAG — to minimalizuje RTN")):
        _ax.bar(range(len(_vals)), _vals, color=_cols, width=0.62)
        for _i, _v in enumerate(_vals):
            _ax.text(_i, _v, f"{_v:.3f}", ha="center", va="bottom", fontsize=8, color=PAL["ink"])
        _ax.set_xticks(range(len(_names)), _names, fontsize=7.5)
        titled(_ax, _t, None, "błąd względny")
    mo.vstack([_fig, mo.md(
        "**Wniosek.** Z `weight_mse` GSQ osiąga mały błąd wag, ale błąd wyjścia jest o rząd wielkości "
        "gorszy niż przy stracie wyjścia (praktycznie poziom RTN): dobre zaokrąglenie to nie to, które jest *blisko wag*, tylko to, którego błędy "
        "*znoszą się na danych*. Zauważ też odwrotność: GSQ z `output_mse` ma **większy** błąd wag niż RTN "
        "— i tak ma być. `hessian_form` daje (z dokładnością do szumu) to samo co `output_mse`.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.2 Gumbel-Softmax kontra prostsze estymatory (ablacja z dodatku L.4)

    Cztery sposoby przepuszczenia gradientu przez wybór dyskretny, wszystko inne bez zmian:

    | wariant | przejście w przód | szum |
    |---|---|---|
    | `gumbel-softmax` (GSQ) | miękka mieszanka | tak |
    | `softmax` | miękka mieszanka | nie |
    | `argmax-ste` | twardy argmax (gradient jak dla softmaxu) | nie |
    | `gumbel-ste` | twardy argmax po dodaniu szumu | tak |
    """)
    return


@app.cell
def _(EXP_STEPS, GROUP, W, X, X_val, exp_Q_gptq, exp_s_gptq, train_gsq):
    RELAX_MODES = ["gumbel-softmax", "softmax", "argmax-ste", "gumbel-ste"]
    relax_hist = {}
    for _mode in RELAX_MODES:
        _runs = [train_gsq(W, X, exp_Q_gptq, exp_s_gptq, GROUP, 2, steps=EXP_STEPS, relax=_mode,
                           seed=_s, X_val=X_val)[1] for _s in range(3)]        # 3 ziarna
        relax_hist[_mode] = {
            "step": _runs[0]["step"],
            "hard": [sum(r["hard"][i] for r in _runs) / 3 for i in range(len(_runs[0]["step"]))],
            "final": [r["hard"][-1] for r in _runs],
        }
    return RELAX_MODES, relax_hist


@app.cell(hide_code=True)
def _(C_GPTQ, C_GSQ, PAL, RELAX_MODES, exp_err_gptq, mo, new_fig, relax_hist, titled):
    _cols = dict(zip(RELAX_MODES, [C_GSQ, PAL["orange"], PAL["yellow"], PAL["magenta"]]))
    _fig, _ax = new_fig(w=9.6, h=3.5)
    for _m in RELAX_MODES:
        _ax.semilogy(relax_hist[_m]["step"], relax_hist[_m]["hard"], color=_cols[_m], linewidth=2.4 if _m == "gumbel-softmax" else 1.7, label=_m)
    _ax.axhline(exp_err_gptq, color=C_GPTQ, linestyle="--", linewidth=1.5, label="GPTQ (start)")
    titled(_ax, "Twardy błąd walidacyjny w trakcie treningu (średnia z 3 ziaren)", "krok", "błąd względny (skala log)")
    _ax.legend(frameon=False, fontsize=8.5, ncols=5, loc="upper center")
    _rows = "\n".join(
        f"| `{m}` | {sum(relax_hist[m]['final']) / 3:.4f} | {min(relax_hist[m]['final']):.4f} – {max(relax_hist[m]['final']):.4f} |"
        for m in RELAX_MODES)
    mo.vstack([_fig, mo.md(
        "| wariant | końcowy błąd (średnia) | zakres z 3 ziaren |\n|---|---|---|\n" + _rows + "\n\n"
        "W pracy (pierwszy blok Llama-3.1-8B, tabela 21) kolejność końcowych błędów to: Gumbel-Softmax < "
        "Gumbel+STE < argmax+STE < softmax, a warianty z szumem poprawiają się równo do samego końca. "
        "Przy ustawieniach domyślnych ta sama kolejność wychodzi na naszej zabawkowej warstwie; różnice są jednak "
        "mniejsze niż w pracy, więc zanim wyciągniesz wniosek, patrz na zakres między ziarnami. "
        "Zmień `EXP_STEPS` albo harmonogram i sprawdź, czy ranking jest stabilny.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.3 Lion kontra AdamW

    Ten sam harmonogram, ten sam lr, te same β. Argument pracy dotyczy sytuacji, w której gradienty
    logitów są *bardzo małe*. W prawdziwym LLM dzieje się tak z dwóch powodów naraz: nasycenia softmaxu
    (lemat B.1) oraz tego, że strata to średnia po ogromnym tensorze aktywacji. Nasza warstwa jest
    mała, więc drugi czynnik symulujemy wprost: mnożymy stratę przez stałą $c$. Matematycznie to ten sam
    problem optymalizacji — minimum się nie zmienia, zmienia się tylko wielkość gradientu.
    """)
    return


@app.cell
def _(EXP_STEPS, GROUP, W, X, X_val, exp_Q_gptq, exp_s_gptq, output_mse, train_gsq):
    def scaled_loss(c):
        return lambda W_soft, W, X: c * output_mse(W_soft, W, X)

    OPT_RUNS = {"Lion, strata × 1": ("lion", 1.0), "AdamW, strata × 1": ("adamw", 1.0),
                "Lion, strata × 1e-11": ("lion", 1e-11), "AdamW, strata × 1e-11": ("adamw", 1e-11)}
    opt_hist = {
        _name: train_gsq(W, X, exp_Q_gptq, exp_s_gptq, GROUP, 2, steps=EXP_STEPS, optimizer=_o,
                         loss_fn=scaled_loss(_c), X_val=X_val)[1]
        for _name, (_o, _c) in OPT_RUNS.items()
    }
    return (opt_hist,)


@app.cell(hide_code=True)
def _(C_GPTQ, C_GSQ, PAL, exp_err_gptq, mo, new_fig, opt_hist, titled):
    _cols = [C_GSQ, PAL["orange"], C_GSQ, PAL["orange"]]
    _fig, _axs = new_fig(ncols=2, w=9.6, h=3.4)
    for _i, ((_n, _h), _c) in enumerate(zip(opt_hist.items(), _cols)):
        _ls = "-" if _i < 2 else ":"
        _axs[0].semilogy(_h["step"], _h["hard"], color=_c, linewidth=2.2, linestyle=_ls, label=f"{_n}: {_h['hard'][-1]:.4f}")
        _axs[1].plot(_h["step"], [100 * c for c in _h["changed"]], color=_c, linewidth=2.2, linestyle=_ls)
    _axs[0].axhline(exp_err_gptq, color=C_GPTQ, linestyle="--", linewidth=1.5, label="GPTQ (start)")
    titled(_axs[0], "Twardy błąd walidacyjny", "krok", "błąd względny (skala log)")
    _axs[0].legend(frameon=False, fontsize=8, title="optymalizator: błąd końcowy", title_fontsize=8)
    titled(_axs[1], "Wagi o zmienionym przypisaniu (te same serie)", "krok", "% wag")
    mo.vstack([_fig, mo.md(
        "**Co widać.** Przy zwykłej skali straty (linie ciągłe) AdamW i Lion dają na tej zabawce praktycznie ten sam wynik — "
        "przewaga Liona z tabeli 5 pracy *nie* odtwarza się tu sama z siebie. Przy małych gradientach (linie kropkowane) "
        "Lion zachowuje się identycznie, bo używa tylko znaku, natomiast AdamW zwalnia: gdy |g| spada poniżej "
        "ε = 10⁻⁸, jego krok maleje proporcjonalnie do gradientu (prawy wykres z sekcji 1.7), logity przesuwają się za mało "
        "i mniej wag zdąży zmienić przypisanie — wynik bywa wtedy gorszy nawet od punktu startowego (szum inicjalizacji przestawił kilka procent wag, a zabrakło ruchu, żeby to naprawić). Kropkowana linia Liona pokrywa się z ciągłą. W AdamW można to łatać większym ε albo lr, ale to dodatkowe strojenie "
        "zależne od problemu — o tym właśnie mówi praca. Zmień wykładnik w `OPT_RUNS` i znajdź próg, przy którym AdamW zaczyna odstawać.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.4 Inicjalizacja: skąd startować i jak zakodować start w logitach

    Dwie osobne kwestie z dodatku L.2: (a) *jakie* przypisania startowe (GPTQ / RTN / losowe),
    (b) *jak* je zapisać w logitach (prior gaussowski po odległości vs naiwne podbicie jednego logitu).
    """)
    return


@app.cell
def _(EXP_STEPS, GROUP, W, X, X_val, exp_Q_gptq, exp_Q_rtn, exp_s_gptq, exp_s_rtn, rel_err, torch, train_gsq):
    _rand_Q = torch.randint(-2, 2, W.shape, generator=torch.Generator().manual_seed(0)).float()
    INIT_RUNS = {
        "GPTQ + prior gaussowski": (exp_Q_gptq, exp_s_gptq, "gauss"),
        "RTN + prior gaussowski": (exp_Q_rtn, exp_s_rtn, "gauss"),
        "GPTQ + naiwne podbicie": (exp_Q_gptq, exp_s_gptq, "simple"),
        "losowe + prior gaussowski": (_rand_Q, exp_s_rtn, "gauss"),
    }
    init_results = {
        _name: rel_err(W, train_gsq(W, X, _Q, _s, GROUP, 2, steps=EXP_STEPS, logit_init=_li, X_val=X_val)[0].hard_weights(), X_val)
        for _name, (_Q, _s, _li) in INIT_RUNS.items()
    }
    return (init_results,)


@app.cell(hide_code=True)
def _(C_GPTQ, C_GSQ, C_RTN, PAL, exp_err_gptq, exp_err_rtn, init_results, mo, new_fig, titled):
    _names = list(init_results)
    _vals = [init_results[n] for n in _names]
    _fig, _ax = new_fig(w=9.6, h=2.9)
    _ax.barh(range(len(_vals)), _vals, color=C_GSQ, height=0.55)
    for _i, _v in enumerate(_vals):
        _ax.text(_v, _i, f"  {_v:.4f}", va="center", fontsize=8.5, color=PAL["ink"])
    _ax.axvline(exp_err_gptq, color=C_GPTQ, linestyle="--", linewidth=1.5, label=f"samo GPTQ: {exp_err_gptq:.4f}")
    _ax.axvline(exp_err_rtn, color=C_RTN, linestyle="--", linewidth=1.5, label=f"samo RTN: {exp_err_rtn:.4f}")
    _ax.set_yticks(range(len(_names)), _names, fontsize=8.5)
    _ax.invert_yaxis()
    _ax.set_xscale("log")
    titled(_ax, "Końcowy błąd GSQ w zależności od inicjalizacji", "błąd względny wyjścia (walidacja, skala log)")
    _ax.legend(frameon=False, fontsize=8.5, loc="upper center")
    mo.vstack([_fig, mo.md(
        "W pracy: RTN ≈ GPTQ jako start (65,3% vs 65,5%), losowy start zawodzi (36,3%), a naiwne podbicie logitu "
        "jest dużo gorsze od priora gaussowskiego (tabele 17–19). Na zabawkowej warstwie odtwarzają się dwa pierwsze efekty: "
        "RTN jest prawie tak dobrym startem jak GPTQ, a start losowy kończy wyraźnie gorzej niż samo GPTQ. "
        "Trzeci efekt się **nie** odtwarza — naiwne podbicie wypada tu tak samo dobrze jak prior gaussowski. "
        "To uczciwe ograniczenie zabawki: przy 4 kandydatach, jednej małej warstwie liniowej i kilkuset krokach kształt priora "
        "ma małe znaczenie; w pracy różnica ujawnia się na stracie całego bloku transformera.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.5 Wszystkie precyzje naraz

    Ternarna (maska × znak), 2 bity (pełna relaksacja), 3 i 4 bity (lokalne przesunięcia) — trzy różne
    parametryzacje, ta sama pętla treningowa.
    """)
    return


@app.cell
def _(EXP_STEPS, GROUP, W, X, X_val, expand, gptq, rel_err, rtn, train_gsq):
    BITS_LIST = ["ternary", 2, 3, 4]
    bits_results = {}
    for _b in BITS_LIST:
        _Qr, _sr = rtn(W, _b, GROUP)
        _Qg, _sg = gptq(W, X, _b, GROUP)
        _qz, _ = train_gsq(W, X, _Qg, _sg, GROUP, _b, steps=EXP_STEPS, alpha=3.0 if _b == "ternary" else 6.0, X_val=X_val)
        bits_results[_b] = (rel_err(W, _Qr * expand(_sr, GROUP), X_val),
                            rel_err(W, _Qg * expand(_sg, GROUP), X_val),
                            rel_err(W, _qz.hard_weights(), X_val))
    return BITS_LIST, bits_results


@app.cell(hide_code=True)
def _(BITS_LIST, C_GPTQ, C_GSQ, C_RTN, bits_results, mo, new_fig, np, titled):
    _fig, _ax = new_fig(w=9.6, h=3.3)
    _x = np.arange(len(BITS_LIST))
    for _k, (_lab, _c) in enumerate((("RTN", C_RTN), ("GPTQ", C_GPTQ), ("GSQ", C_GSQ))):
        _v = [bits_results[b][_k] for b in BITS_LIST]
        _ax.bar(_x + (_k - 1) * 0.27, _v, width=0.25, color=_c, label=_lab)
    _ax.set_yscale("log")
    _ax.set_xticks(_x, ["ternarna\n1,58 b", "2 bity", "3 bity", "4 bity"])
    titled(_ax, "Względny błąd wyjścia warstwy wg precyzji", None, "błąd (skala log)")
    _ax.legend(frameon=False, fontsize=8.5, ncols=3)
    _rows = "\n".join(
        f"| {('ternarna' if b == 'ternary' else str(b) + ' bity')} | {r:.4f} | {g:.4f} | {q:.4f} | {g / q:.1f}× |"
        for b, (r, g, q) in bits_results.items())
    mo.vstack([_fig, mo.md(
        "| precyzja | RTN | GPTQ | GSQ | GSQ vs GPTQ |\n|---|---|---|---|---|\n" + _rows + "\n\n"
        f"Ternarny GSQ ({bits_results['ternary'][2]:.4f}) kontra 2-bitowe GPTQ ({bits_results[2][1]:.4f}): w pracy ternarny "
        "GSQ dorównuje 2-bitowym metodom bazowym lub je wyprzedza na Llama-3.1-8B — porównaj te dwie liczby tutaj. "
        "Względny zysk GSQ nad GPTQ jest podobny przy każdej precyzji, czyli lokalne przesunięcia (3–4 bity) "
        "nie ustępują pełnej relaksacji.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.6 Jak daleko do optimum? Porównanie z przeszukiwaniem wyczerpującym

    Na prawdziwej warstwie nie wiemy, jak dobre jest *najlepsze możliwe* przypisanie. Ale dla wiersza
    z 8 wagami i siatką 2-bitową kombinacji jest tylko $4^8 = 65\,536$ — można sprawdzić wszystkie.
    Robimy to dla 48 niezależnych wierszy naraz, ze skalami zamrożonymi na wartościach z RTN
    (`lr_scale=0`), żeby wszystkie metody rozwiązywały *dokładnie ten sam* problem dyskretny.
    """)
    return


@app.cell
def _(expand, gptq, make_problem, rtn, torch, train_gsq):
    bf_W, bf_X, _ = make_problem(n_out=48, n_in=8, n_cal=256, rank=4, noise=0.5, seed=1)
    bf_H = bf_X.T @ bf_X / bf_X.shape[0]
    bf_Q_rtn, bf_s = rtn(bf_W, 2, 8)
    bf_Q_gptq, _ = gptq(bf_W, bf_X, 2, 8)
    _qz, _ = train_gsq(bf_W, bf_X, bf_Q_gptq, bf_s, 8, 2, steps=600, lr_scale=0.0)
    bf_Q_gsq = _qz.hard_q()

    def row_loss(Q):                                       # strata wyjścia każdego wiersza osobno
        D = Q * expand(bf_s, 8) - bf_W
        return ((D @ bf_H) * D).sum(-1)

    # wszystkie 4^8 przypisań jednego wiersza
    _all = torch.cartesian_prod(*[torch.tensor([-2.0, -1.0, 0.0, 1.0])] * 8)           # (65536, 8)
    bf_opt = torch.stack([
        (((_all * bf_s[r] - bf_W[r]) @ bf_H) * (_all * bf_s[r] - bf_W[r])).sum(-1).min()
        for r in range(bf_W.shape[0])
    ])
    bf_losses = {"RTN": row_loss(bf_Q_rtn), "GPTQ": row_loss(bf_Q_gptq), "GSQ": row_loss(bf_Q_gsq)}
    return bf_losses, bf_opt


@app.cell(hide_code=True)
def _(C_GPTQ, C_GSQ, C_RTN, PAL, bf_losses, bf_opt, mo, new_fig, titled):
    _fig, _axs = new_fig(ncols=2, w=9.6, h=3.3)
    _cols = {"RTN": C_RTN, "GPTQ": C_GPTQ, "GSQ": C_GSQ}
    _lim = [bf_opt.min().item() * 0.7, max(v.max().item() for v in bf_losses.values()) * 1.3]
    for _n, _v in bf_losses.items():
        _axs[0].scatter(bf_opt, _v, s=22, color=_cols[_n], label=_n, alpha=0.9, edgecolors="white", linewidths=0.5)
    _axs[0].plot(_lim, _lim, color=PAL["muted"], linewidth=1, linestyle=":")
    _axs[0].set_xscale("log"); _axs[0].set_yscale("log")
    titled(_axs[0], "Każdy punkt = jeden wiersz (linia = optimum)", "strata optymalna (brute force)", "strata metody")
    _axs[0].legend(frameon=False, fontsize=8.5)
    _hit = {n: 100 * (v <= bf_opt * (1 + 1e-5)).float().mean().item() for n, v in bf_losses.items()}
    _gap = {n: (v.sum() / bf_opt.sum()).item() for n, v in bf_losses.items()}
    _axs[1].bar(range(3), list(_hit.values()), color=[_cols[n] for n in _hit], width=0.55)
    for _i, (_n, _v) in enumerate(_hit.items()):
        _axs[1].text(_i, _v + 1.5, f"{_v:.0f}%", ha="center", fontsize=9, color=PAL["ink"])
    _axs[1].set_xticks(range(3), list(_hit))
    _axs[1].set_ylim(0, 110)
    titled(_axs[1], "Wiersze, w których metoda znalazła optimum globalne", None, "% wierszy")
    mo.vstack([_fig, mo.md(
        f"Łączna strata względem optimum: RTN **{_gap['RTN']:.2f}×**, GPTQ **{_gap['GPTQ']:.2f}×**, "
        f"GSQ **{_gap['GSQ']:.2f}×**. To jest teza pracy w miniaturze: przy tej samej siatce i tych samych skalach "
        "zostaje dużo do wygrania samym *lepszym przeszukaniem przypisań* — „luka optymalizacyjna”, nie luka formatu. "
        "GSQ też nie jest wyrocznią: to metoda gradientowa na problemie kombinatorycznym, więc część wierszy kończy w "
        "minimum lokalnym. Im silniej skorelowane wejścia (spróbuj `rank=3, noise=0.2`), tym trudniejszy problem i tym "
        "dalej do optimum mają wszystkie trzy metody.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 5. Kwantyzacja wektorowa i kratowa (trellis): czym się różni i dlaczego jest trudna

    GSQ definiuje się przez kontrast z „drugą falą” metod. Żeby docenić zarówno ich przewagę, jak i
    cenę, zbudujmy obie w miniaturze.

    ## 5.1 Trzy reprezentacje

    | | skalarna (RTN, GPTQ, **GSQ**) | wektorowa — VQ (AQLM, QuIP#, GPTVQ) | kratowa — TCQ (QTIP) |
    |---|---|---|---|
    | co kodujemy | jedną wagę | grupę $d$ wag naraz (zwykle 2–8) | długi ciąg wag (np. 256) jako ścieżkę w kracie |
    | co przechowujemy | $b$-bitowy indeks na wagę + skala grupy | indeks do **słownika** $2^{bd}$ wektorów + sam słownik | $k$ bitów na wagę; waga = funkcja okna $L$ ostatnich bitów |
    | dozwolone punkty | iloczyn kartezjański siatek 1D (kostka) | dowolny układ punktów w $\mathbb{R}^d$ | $2^L$ wartości, ale z ograniczeniem przejść między sąsiadami |
    | dekodowanie | `q * s` | odczyt z tablicy (lub suma kilku tablic) | okno bitowe → tablica / mała funkcja mieszająca |
    | mnożenie macierzy | bezpośrednio na liczbach całkowitych (jądra INT) | po zdekodowaniu do FP16 | po zdekodowaniu do FP16 |
    | kwantyzacja = | zaokrąglenie (+ optymalizacja przypisań) | szukanie najbliższego kodu + **uczenie słownika** | algorytm Viterbiego |

    **Skąd bierze się przewaga VQ?** Z geometrii. Kwantyzator skalarny dzieli przestrzeń na
    prostopadłościany ustawione wzdłuż osi. Kwantyzator wektorowy może (a) układać komórki gęściej
    niż kostki (*zysk wypełnienia przestrzeni*, maks. 1,53 dB, czyli ok. 0,25 bita) i (b) dopasować gęstość punktów do
    łącznego rozkładu wag, np. nie marnować kodów na rogi kostki, gdzie gaussowskie wagi prawie nie
    występują (*zysk kształtu*). Teoria informacji mówi, że dla źródła gaussowskiego o wariancji 1
    przy $R$ bitach na wymiar nie da się zejść poniżej $D(R) = 2^{-2R}$ — a zbliżamy się do tej
    granicy dopiero, gdy wymiar bloku rośnie.

    Poniżej: 2-wymiarowe „wagi” z rozkładu normalnego, słowniki uczone algorytmem k-średnich.
    """)
    return


@app.cell
def _(torch):
    def kmeans(data, k, iters=30, seed=0):
        """Algorytm Lloyda: uczy słownik k wektorów minimalizujący błąd średniokwadratowy."""
        g = torch.Generator().manual_seed(seed)
        C = data[torch.randperm(len(data), generator=g)[:k]].clone()
        for _ in range(iters):
            idx = torch.cdist(data, C).argmin(1)                             # przypisz do najbliższego kodu
            sums = torch.zeros_like(C).index_add_(0, idx, data)
            cnt = torch.bincount(idx, minlength=k).unsqueeze(1)
            C = torch.where(cnt > 0, sums / cnt.clamp(min=1), C)             # przesuń kod do środka komórki
        return C

    def vq_mse(data, C):
        """Błąd na jeden wymiar po zakodowaniu każdego wektora najbliższym kodem."""
        return (torch.cdist(data, C).min(1).values ** 2).mean().item() / data.shape[1]

    def gsq_grid_mse(x, bits, n=200):
        """Najlepsza symetryczna siatka GSQ {-2^(b-1)…2^(b-1)-1}·s dla danych 1D (przeszukanie skali s)."""
        lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        s = torch.linspace(0.02, 3.0, n).view(-1, 1)
        return ((torch.clamp(torch.round(x.view(1, -1) / s), lo, hi) * s - x.view(1, -1)) ** 2).mean(1).min().item()

    return gsq_grid_mse, kmeans, vq_mse


@app.cell(hide_code=True)
def _(mo):
    vq_bits = mo.ui.slider(2, 3, 1, value=2, label="bity na wagę", show_value=True)
    vq_bits
    return (vq_bits,)


@app.cell(hide_code=True)
def _(PAL, gsq_grid_mse, kmeans, mo, new_fig, titled, torch, vq_bits, vq_mse):
    _b = vq_bits.value
    _g = torch.Generator().manual_seed(0)
    _train, _test = torch.randn(16384, 4, generator=_g), torch.randn(16384, 4, generator=_g)

    _c1 = kmeans(_train[:, :1], 2**_b)                                        # skalarny Lloyd-Max
    _c2 = kmeans(_train[:, :2], 2 ** (2 * _b))                                # VQ 2D
    _res = {"siatka GSQ\n(równomierna,\nbez zero-pointu)": gsq_grid_mse(_test[:, 0], _b),
            "skalarna\noptymalna\n(Lloyd-Max)": vq_mse(_test[:, :1], _c1),
            f"VQ 2D\n{2 ** (2 * _b)} kodów": vq_mse(_test[:, :2], _c2)}
    if 4 * _b <= 8:
        _res[f"VQ 4D\n{2 ** (4 * _b)} kodów"] = vq_mse(_test, kmeans(_train, 2 ** (4 * _b)))
    _bound = 2.0 ** (-2 * _b)

    _fig, _axs = new_fig(ncols=3, w=10.0, h=3.5)
    _prod = torch.cartesian_prod(_c1[:, 0], _c1[:, 0])
    for _ax, _C, _t in ((_axs[0], _prod, f"Skalarna: {2**_b}×{2**_b} punktów na siatce"),
                        (_axs[1], _c2, f"Wektorowa 2D: {2 ** (2 * _b)} punktów dowolnie")):
        _ax.scatter(_test[:3000, 0], _test[:3000, 1], s=2, color="#d5dde8")
        _ax.scatter(_C[:, 0], _C[:, 1], s=20, color=PAL["blue"], zorder=3)
        _ax.set_xlim(-3.2, 3.2); _ax.set_ylim(-3.2, 3.2); _ax.set_aspect("equal")
        titled(_ax, _t, "w₁", "w₂")
    _cols = [PAL["orange"], PAL["aqua"], PAL["blue"], PAL["violet"]]
    _axs[2].bar(range(len(_res)), list(_res.values()), color=_cols[: len(_res)], width=0.6)
    for _i, _v in enumerate(_res.values()):
        _axs[2].text(_i, _v, f"{_v:.4f}", ha="center", va="bottom", fontsize=8, color=PAL["ink"])
    _axs[2].axhline(_bound, color=PAL["ink"], linestyle="--", linewidth=1.2, label=f"granica teorii informacji: {_bound:.4f}")
    _axs[2].set_ylim(0, max(_res.values()) * 1.3)
    _axs[2].legend(frameon=False, fontsize=7.5, loc="upper right")
    _axs[2].set_xticks(range(len(_res)), list(_res), fontsize=7)
    titled(_axs[2], "Błąd średniokwadratowy na wagę", None, None)
    mo.vstack([_fig, mo.md(
        f"""
        Zwróć uwagę na trzy rzeczy:

        1. **Punkty VQ nie leżą na siatce** — w rogach jest ich mniej, w środku układają się w strukturę
           zbliżoną do heksagonalnej. Każdy krok w stronę większego wymiaru zmniejsza błąd, ale powoli.
        2. **Słownik rośnie wykładniczo**: przy {_b} bitach na wagę blok 2D to {2 ** (2 * _b)} kodów, 4D — {2 ** (4 * _b):,},
           8D — {2 ** (8 * _b):,}{"" if 4 * _b <= 8 else " (dlatego słupek 4D został tu pominięty)"}. Żeby uzyskać większy zysk, trzeba
           struktury: słowniki addytywne (AQLM), kraty algebraiczne typu E₈ (QuIP#) albo kody kratowe (QTIP).
        3. **Siatka GSQ wypada najgorzej pod względem błędu wag** — jest równomierna i niesymetryczna, nie
           dopasowuje się do rozkładu. A mimo to GSQ konkuruje z VQ pod względem jakości *modelu*. Powód znasz z
           sekcji 4.1 i 4.6: błąd wag to nie błąd wyjścia. Lepsza reprezentacja daje lepszy punkt startowy,
           ale o wyniku w dużej mierze decyduje **optymalizacja przypisań względem wyjścia**.
        """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.2 Kwantyzacja kratowa (TCQ) w 25 liniach

    QTIP omija wykładniczy słownik inaczej. Wyobraź sobie rejestr przesuwny o długości $L$ bitów.
    Dla każdej kolejnej wagi wsuwamy do niego $k$ nowych bitów (to jest nasz budżet: $k$ bitów na wagę),
    a wartość wagi odczytujemy z tablicy indeksowanej **całym** rejestrem:

    $$\text{stan}_t = \big((\text{stan}_{t-1} \ll k)\ |\ \text{nowe bity}_t\big)\ \bmod 2^L, \qquad \hat w_t = \mathrm{LUT}[\text{stan}_t].$$

    Każda waga ma więc do dyspozycji $2^L$ możliwych wartości (np. 65 536 przy $L=16$), choć płacimy
    tylko $k$ bitów — bo sąsiednie wagi współdzielą $L-k$ bitów stanu. Ceną jest ograniczenie: nie każda
    sekwencja wartości jest osiągalna. Najlepszą osiągalną sekwencję (ścieżkę w kracie stanów) znajduje
    **algorytm Viterbiego** — programowanie dynamiczne o koszcie $O(2^L \cdot 2^k \cdot T)$.
    """)
    return


@app.cell
def _(torch):
    def trellis_quantize(x, L, k, lut):
        """Krata „bitshift” jak w QTIP: stan = ostatnie L bitów, k nowych bitów na wagę. Zwraca ścieżkę stanów."""
        n_states = 2**L
        s = torch.arange(n_states)
        # poprzednicy stanu s': wszystkie stany, które po wsunięciu k bitów dają s'
        pred = (s >> k)[:, None] | (torch.arange(2**k)[None, :] << (L - k))        # (stany, 2^k)
        cost = (x[0] - lut) ** 2                                                    # stan początkowy dowolny
        back = []
        for t in range(1, len(x)):                                                  # Viterbi: w przód
            best, arg = cost[pred].min(1)
            cost = best + (x[t] - lut) ** 2
            back.append(arg)
        state = cost.argmin()
        path = [state]
        for arg in reversed(back):                                                  # Viterbi: odtworzenie ścieżki
            state = pred[state, arg[state]]
            path.append(state)
        return torch.stack(path[::-1])

    def trellis_decode(bits, L, k, lut):
        """Dekoder: waga t = LUT[okno L bitów zaczynające się na pozycji t·k]. Każdą wagę da się zdekodować niezależnie."""
        n = (len(bits) - L) // k + 1
        pow2 = 2 ** torch.arange(L - 1, -1, -1)
        return torch.stack([lut[(bits[t * k: t * k + L] * pow2).sum()] for t in range(n)])

    def path_to_bits(path, L, k):
        """Strumień bitów: L bitów pierwszego stanu, potem k najmłodszych bitów każdego kolejnego."""
        first = [(path[0] >> i) & 1 for i in range(L - 1, -1, -1)]
        rest = [(st >> i) & 1 for st in path[1:] for i in range(k - 1, -1, -1)]
        return torch.stack(first + rest)

    return path_to_bits, trellis_decode, trellis_quantize


@app.cell(hide_code=True)
def _(mo):
    tcq_k = mo.ui.slider(1, 3, 1, value=2, label="k: bity na wagę", show_value=True)
    tcq_k
    return (tcq_k,)


@app.cell
def _(path_to_bits, tcq_k, torch, trellis_decode, trellis_quantize):
    _g = torch.Generator().manual_seed(0)
    tcq_x = torch.randn(2048, generator=_g)                      # ciąg „wag” ~ N(0,1)
    tcq_Ls = list(range(tcq_k.value, 13))
    tcq_mse = []
    for _L in tcq_Ls:
        _errs = []
        for _seed in range(2):                                                      # średnia z 2 losowych tablic
            _lut = torch.randn(2**_L, generator=torch.Generator().manual_seed(100 * _seed + _L))
            _path = trellis_quantize(tcq_x, _L, tcq_k.value, _lut)
            _errs.append(((_lut[_path] - tcq_x) ** 2).mean().item())
        tcq_mse.append(sum(_errs) / len(_errs))

    # kontrola: dekoder z samego strumienia bitów odtwarza dokładnie to samo (ostatnia krata, pierwsze 64 wagi)
    _bits = path_to_bits(_path, _L, tcq_k.value)
    tcq_roundtrip_ok = bool(torch.equal(trellis_decode(_bits, _L, tcq_k.value, _lut)[:64], _lut[_path][:64]))
    tcq_bits_per_weight = len(_bits) / len(tcq_x)
    tcq_scalar_mse = {1: 0.3634, 2: 0.1175, 3: 0.03454}[tcq_k.value]       # znane wartości Lloyda-Maxa dla N(0,1)
    return tcq_Ls, tcq_bits_per_weight, tcq_mse, tcq_roundtrip_ok, tcq_scalar_mse


@app.cell(hide_code=True)
def _(PAL, mo, new_fig, tcq_Ls, tcq_bits_per_weight, tcq_k, tcq_mse, tcq_roundtrip_ok, tcq_scalar_mse, titled):
    _fig, _ax = new_fig(w=9.6, h=3.4)
    _ax.plot(tcq_Ls, tcq_mse, color=PAL["blue"], linewidth=2, marker="o", markersize=6, label="krata + Viterbi (losowa LUT)")
    _ax.axhline(tcq_scalar_mse, color=PAL["aqua"], linestyle="--", linewidth=1.5, label=f"optymalna skalarna (Lloyd-Max): {tcq_scalar_mse:.4f}")
    _ax.axhline(2.0 ** (-2 * tcq_k.value), color=PAL["ink"], linestyle="--", linewidth=1.2, label=f"granica teorii informacji: {2.0 ** (-2 * tcq_k.value):.4f}")
    _ax.text(tcq_Ls[-1], tcq_mse[-1], f"  {tcq_mse[-1]:.4f}", fontsize=8.5, va="center", color=PAL["ink"])
    _ax.set_xticks(tcq_Ls)
    _ax.set_xlim(tcq_Ls[0] - 0.3, tcq_Ls[-1] + 0.9)
    _ax.set_yscale("log")
    titled(_ax, f"Błąd na wagę przy {tcq_k.value} bitach/wagę w funkcji długości rejestru L", "L — liczba bitów stanu (2^L stanów)", "błąd średniokwadratowy (skala log)")
    _ax.legend(frameon=False, fontsize=8.5)
    mo.vstack([_fig, mo.md(
        f"""
        Przy $L = k$ krata degeneruje się do zwykłej kwantyzacji skalarnej z *losowym* słownikiem (stąd słaby
        wynik na lewym końcu). Każdy dodatkowy bit stanu podwaja liczbę wartości dostępnych dla wagi i błąd spada
        poniżej najlepszego kwantyzatora skalarnego, w stronę granicy teoretycznej — **bez zwiększania liczby bitów na wagę**
        (tu: {tcq_bits_per_weight:.3f} bita/wagę łącznie z nagłówkiem stanu początkowego; QTIP usuwa nagłówek kratą
        „zapętloną”, *tail-biting*). QTIP używa $L = 16$ — czyli $2^{{16}}$ stanów w Viterbim na każdy ciąg wag.
        Kontrola dekodera ze strumienia bitów: **{"zgodny" if tcq_roundtrip_ok else "NIEZGODNY"}**.
        """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.3 Dlaczego to jest trudne w implementacji

    Miniatury powyżej mają po 25 linii. Trudność zaczyna się przy przejściu od „mały błąd wag na
    gaussowskich danych” do „szybki, dokładny model o bilionie parametrów”. Praca GSQ streszcza to tak:
    metody drugiej fali „substantially reduce accuracy loss at 2–3 bits per parameter; yet (…) the resulting
    representations are considerably harder to implement and scale”, a za Tseng i in. (QTIP) dodaje, że
    mimo dużej oszczędności pamięci dają one „only small decoding speedups vs BF16 due to format complexity”.
    Rozłóżmy to na czynniki.

    **1. Dekodowanie stoi między pamięcią a mnożeniem macierzy.**
    Format skalarny jest *liniowy*: $\hat W x = s\cdot(Qx)$, więc mnożenie można wykonać wprost na
    małych liczbach całkowitych, a skalę zaaplikować raz na grupę — po to istnieją jądra INT
    (Marlin, Humming, llama.cpp). Kod VQ lub stan kraty to *indeks do tablicy*: nie da się go
    pomnożyć przez aktywację. Trzeba najpierw odtworzyć wagi FP16 (odczyty z tablic o losowych adresach,
    w QTIP — wycinanie niewyrównanych okien bitowych), a dopiero potem liczyć gęsty iloczyn.
    Oszczędza się pamięć i przepustowość, ale nie arytmetykę. Dla porównania GSQ raportuje 4,8–6,2×
    większą przepustowość niż BF16 na Llama-3.1-70B (tabela 2), właśnie dzięki jądrom całkowitoliczbowym.

    **2. Słownik jest częścią modelu i musi mieścić się w pamięci podręcznej.**
    Słownik 8D przy 2 bitach to $2^{16}$ wektorów. Jeśli nie mieści się w cache L1/L2, każdy odczyt jest
    chybieniem. Stąd cała inżynieria: kraty E₈ o strukturze algebraicznej (QuIP#), kilka małych
    słowników sumowanych (AQLM), „kody obliczane” zamiast tablic (warianty 1MAD/3INST w QTIP — wartość
    wagi wyliczana krótką funkcją mieszającą ze stanu). Każde z tych rozwiązań to osobny, ręcznie
    strojony dekoder na każdą platformę sprzętową.

    **3. Kwantyzacja jest kosztownym problemem kombinatorycznym *jeszcze przed* optymalizacją wyjścia.**
    W formacie skalarnym „najbliższy punkt” to `round`. W VQ to przeszukanie słownika; przy słownikach
    addytywnych (AQLM) — przeszukiwanie wiązkowe po kombinacjach kodów; w QTIP — Viterbi z $2^{16}$
    stanami na każdy ciąg wag. A potem trzeba to jeszcze pogodzić z hesjanem (GPTVQ i QTIP osadzają
    kwantyzator w pętli typu GPTQ/LDLQ) i — w AQLM — na przemian uczyć słowniki i kody. Kompresja modelu 70B
    liczona jest w GPU-dniach.

    **4. Wagi trzeba najpierw „zgaussować”.**
    Stałe słowniki (E₈, losowa LUT) są dobre dla wag ≈ i.i.d. gaussowskich. Prawdziwe wagi takie nie są,
    więc QuIP# i QTIP mnożą je z obu stron przez losowe macierze ortogonalne (transformata Hadamarda,
    *incoherence processing*). To dodatkowe transformaty w każdym przejściu w przód i kolejny element,
    który jądro inferencyjne musi obsługiwać.

    **5. Dostrajanie po kwantyzacji jest trudne.**
    Kody dyskretne nie mają gradientu, a zmiana jednego kodu zmienia całą grupę wag (w kracie — wpływa na
    sąsiadów przez wspólny stan). Zwykle dostraja się więc tylko parametry ciągłe (słowniki, skale);
    PV-Tuning to osobna praca poświęcona temu, jak w ogóle optymalizować kody. W GSQ przypisania i skale
    są uczone łącznie od początku, bo każda waga ma własną, niezależną decyzję o 3–5 kandydatach.

    **6. Skala i ekosystem.**
    Słowniki per warstwa/ekspert, pamięć kalibracji i czas kwantyzacji rosną z liczbą tensorów. Dla modeli MoE
    z setkami ekspertów na warstwę (Kimi-K2.5: 384) metody VQ nie zostały dotąd zastosowane; GSQ rozwiązuje
    niezależny problem dla każdego eksperta. Do tego format wyjściowy GSQ to zwykłe `compressed-tensors`/GGUF
    K-Quant — działa w vLLM, llama.cpp i Ollamie bez zmian, a mieszanie precyzji między warstwami jest trywialne.

    ### Uczciwy bilans

    | | VQ / krata | GSQ |
    |---|---|---|
    | ekspresyjność formatu przy stałej liczbie bitów | **większa** (sekcje 5.1–5.2) | mniejsza: sztywna siatka |
    | jakość przy 2 bitach (Llama-3.1-70B, średnia 5 zadań) | QTIP 77,25 · PV-Tuning 76,27 | 75,57 (GPTQ: 57,38, EfficientQAT: 71,43) |
    | przy 3 bitach (70B) | QTIP 78,17 | 77,99 |
    | pamięć *podczas* kwantyzacji | słowniki + stany przeszukiwania | logity: 2–5× rozmiar wag bloku |
    | inferencja | dekoder + gęste FP16 | jądra INT, 4,8–6,2× szybciej niż BF16 |

    Autorzy sami zaznaczają (dodatek F): wyniki **nie** znaczą, że kwantyzacja skalarna dorównuje
    wektorowej w ogólności — VQ i kraty pozostają bardziej ekspresyjne i mogą wygrywać tam, gdzie
    wyspecjalizowany dekoder jest akceptowalny. Teza jest węższa: większość dotychczasowej luki
    wynikała ze słabej optymalizacji przypisań, nie z formatu.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 6. Podsumowanie

    **GSQ w pięciu zdaniach.**

    1. Każda waga dostaje kilka logitów — po jednym na kandydujący punkt siatki (2 bity: 4; ternarna: 2 decyzje binarne; ≥ 3 bity: 5 lokalnych przesunięć).
    2. W przejściu w przód waga jest *mieszanką* kandydatów z wagami $\mathrm{softmax}((\kappa\ell + \text{szum Gumbela})/\tau)$, pomnożoną przez uczoną skalę grupy.
    3. Minimalizujemy błąd wyjścia warstwy/bloku względem modelu oryginalnego; $\tau$ maleje, $\kappa$ rośnie, więc mieszanka twardnieje do jednego punktu.
    4. Start z GPTQ/RTN zakodowany priorem gaussowskim po odległości; optymalizator Lion, bo gradienty logitów znikają wykładniczo.
    5. Na końcu: wyrzuć szum, weź argmax — wynik to zwykłe liczby całkowite + skale, gotowe dla istniejących jąder.

    **Ograniczenia (dodatek F pracy):** logity kosztują pamięć proporcjonalną do liczby kandydatów (stąd
    praca blok po bloku i lokalne przesunięcia); metoda potrzebuje sensownej inicjalizacji; format
    skalarny pozostaje mniej ekspresyjny niż VQ/kraty.

    ## Zadania do samodzielnego zbadania

    1. **Szum inny niż Gumbel.** Podmień `gumbel_noise` na szum gaussowski o wariancji $\pi^2/6$. Czy wynik się zmienia (dodatek L.5)? A po przemnożeniu szumu przez $c = 0{,}5$ i $c = 2$?
    2. **Akumulacja gradientów.** Uruchom `train_gsq(..., accum=4)` przy tej samej liczbie kroków. Czy uśrednianie po niezależnych próbkach szumu pomaga?
    3. **Zamrożone skale.** Ustaw `lr_scale=0.0`. Ile z zysku GSQ pochodzi z przypisań, a ile ze skal?
    4. **Pełna relaksacja przy 3 bitach.** Wymuś `mode="full"` dla `bits=3` (8 logitów) i porównaj z lokalnymi przesunięciami — wynik i histogram Δ.
    5. **Od warstwy do bloku.** Zbuduj `y = W₂·silu(W₁x)` i porównaj: (a) GSQ na każdej warstwie osobno ze stratą liniową, (b) obie warstwy łącznie ze stratą wyjścia bloku (wystarczy odpowiednia `loss_fn` i dwa kwantyzatory w jednym optymalizatorze).
    6. **Harmonogram κ.** Tabela 24 mówi, że κ: 10 → 50 jest wyraźnie gorsze, a 1000 → 5000 też. Odtwórz krzywą „błąd końcowy vs κ” w laboratorium.
    7. **Krata z lepszą tablicą.** W sekcji 5.2 zastąp losową LUT tablicą dostrojoną k-średnimi na stanach wybranych przez Viterbiego. O ile spada błąd przy małym $L$?

    ## Literatura

    * Dadgarnia i in., *GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling*, arXiv:2604.18556 (2026) — praca źródłowa; numery tabel i dodatków w tym notatniku odnoszą się do wersji v3.
    * Jang, Gu, Poole, *Categorical Reparameterization with Gumbel-Softmax*, ICLR 2017; Maddison, Mnih, Teh, *The Concrete Distribution*, ICLR 2017 — relaksacja.
    * Frantar i in., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, ICLR 2023 — metoda bazowa i inicjalizacja.
    * Chen i in., *Symbolic Discovery of Optimization Algorithms*, NeurIPS 2023 — optymalizator Lion.
    * Nagel i in., *Up or Down? Adaptive Rounding for Post-Training Quantization* (AdaRound), ICML 2020; Louizos i in., *Relaxed Quantization for Discretized Neural Networks*, ICLR 2019; Fang i in., *MaskLLM*, NeurIPS 2024 — pokrewne relaksacje wyborów dyskretnych.
    * Egiazarian i in., *Extreme Compression of Large Language Models via Additive Quantization* (AQLM), ICML 2024.
    * Tseng i in., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*, ICML 2024.
    * van Baalen i in., *GPTVQ: The Blessing of Dimensionality for LLM Quantization*, 2024.
    * Tseng i in., *QTIP: Quantization with Trellises and Incoherence Processing*, NeurIPS 2024.
    * Malinovskii i in., *PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression*, NeurIPS 2024.
    """)
    return


if __name__ == "__main__":
    app.run()
