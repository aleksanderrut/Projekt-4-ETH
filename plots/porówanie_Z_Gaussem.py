from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

# Folder z wynikami (dla skryptu umieszczonego w folderze scripts)
FOLDER = Path(__file__).resolve().parent.parent / "data"
FOLDER_WYKRESY = FOLDER.parent / "plots"

# PARAMETRY UKŁADU
L = 15
J = 1.0
DELTA = 0.75
PBC = True
MAG = -2.5

J2 = 0.0
G = 0.0
HBD = 0.0
REZIM = "non-ETH"

# J2 = 1.0
# G = 1.0
# HBD = 0.1
# REZIM = "ETH"

# PARAMETRY HISTOGRAMU (zgodne z Julią)
E_MIN = -0.1
E_MAX = 0.1
OMEGA_MIN = -0.1
OMEGA_MAX = 0.1
LICZBA_BINOW = 61

# USTAWIENIA WYKRESÓW
FIGSIZE = (10, 6)
FIGSIZE_ZBIORCZY = (15, 10)
GRUBOSC_LINII = 2.5
ALPHA_SLUPKOW = 0.75
ROZJASNIENIE = 0.60
DPI = 300

LOG_Y = False

X_LIM = None
Y_LIM = None

KOLORY = {
    "A1": "#1f77b4",
    "A2": "#d97918",
    "A3": "#2ca02c",
    "A4": "#9467bd",
}


def main():
    FOLDER_WYKRESY.mkdir(parents=True, exist_ok=True)

    parametry = (
        f"L{L}_J{J}_Delta{DELTA}_J2{J2}_g{G}"
        f"_hbd{HBD}_mag{MAG}_PBC{str(PBC).lower()}"
    )

    tytul = (
        f"Reżim {REZIM}: "
        rf"$L={L},\ J={J},\ \Delta={DELTA},\ J_2={J2},\ "
        rf"g={G},\ h_{{bd}}={HBD},\ S^z_{{\mathrm{{tot}}}}={MAG}$"
        f", {'PBC' if PBC else 'OBC'}"
    )

    okna = (
        f"Emin{E_MIN}_Emax{E_MAX}"
        f"_wmin{OMEGA_MIN}_wmax{OMEGA_MAX}_bins{LICZBA_BINOW}"
    )
    skala = "logy" if LOG_Y else "lin"

    dane_wszystkie = {}

    # Wczytanie histogramów oraz dokładnych średnich i wariancji z Julii
    for nazwa in KOLORY:
        plik_hist = FOLDER / f"hist_{nazwa}_{parametry}_{okna}.data"
        plik_stat = FOLDER / f"hist_statystyki_{nazwa}_{parametry}_{okna}.data"

        histogram = np.loadtxt(plik_hist, ndmin=2)
        mu, wariancja, liczba_par = np.loadtxt(plik_stat).ravel()
        liczba_par = int(liczba_par)

        dane_wszystkie[nazwa] = (histogram, mu, wariancja, liczba_par)

        print(
            f"{nazwa}: średnia = {mu:.6e}, "
            f"wariancja = {wariancja:.6e}, liczba par = {liczba_par}"
        )

    # Cztery osobne wykresy i piąty ze wszystkimi histogramami w panelu 2x2
    zestawy = [(nazwa,) for nazwa in KOLORY]
    zestawy.append(tuple(KOLORY))

    for zestaw in zestawy:
        if len(zestaw) == 1:
            fig, ax = plt.subplots(figsize=FIGSIZE)
            osie = [ax]
        else:
            fig, osie = plt.subplots(2, 2, figsize=FIGSIZE_ZBIORCZY)
            osie = osie.ravel()

        for ax, nazwa in zip(osie, zestaw):
            numer = nazwa[1:]
            kolor = KOLORY[nazwa]
            histogram, mu, wariancja, liczba_par = dane_wszystkie[nazwa]

            jasny_kolor = (
                np.array(to_rgb(kolor)) * (1 - ROZJASNIENIE)
                + np.ones(3) * ROZJASNIENIE
            )

            srodki = histogram[:, 0]
            gestosc = histogram[:, 1]
            szerokosc_binu = srodki[1] - srodki[0]

            if wariancja > 0 and np.isfinite(wariancja):
                # Histogram jest już znormalizowany przez Julię.
                ax.bar(
                    srodki, gestosc,
                    width=szerokosc_binu,
                    color=jasny_kolor,
                    edgecolor=kolor,
                    linewidth=0.6,
                    alpha=ALPHA_SLUPKOW,
                    label=f"Histogram, N={liczba_par}",
                    zorder=2,
                )

                # Gęstość Gaussa z dokładną średnią i wariancją
                sigma = np.sqrt(wariancja)

                x_min = min(srodki[0] - szerokosc_binu / 2, mu - 4 * sigma)
                x_max = max(srodki[-1] + szerokosc_binu / 2, mu + 4 * sigma)

                # Dodatkowe punkty wokół maksimum, również dla wąskiego Gaussa
                x = np.unique(np.r_[
                    np.linspace(x_min, x_max, 1000),
                    np.linspace(mu - 4 * sigma, mu + 4 * sigma, 1000)
                ])

                gauss = np.exp(-0.5 * ((x - mu) / sigma)**2) / (
                    np.sqrt(2 * np.pi) * sigma
                )

                ax.plot(
                    x, gauss,
                    color=kolor,
                    linewidth=GRUBOSC_LINII,
                    label="Gauss",
                    zorder=3,
                )

                if LOG_Y:
                    ax.set_yscale("log")

            elif wariancja == 0:
                # Przy zerowej wariancji nie istnieje zwykła gęstość Gaussa.
                ax.axvline(
                    mu,
                    color=kolor,
                    linewidth=GRUBOSC_LINII,
                    label="Rozkład skupiony w średniej (zerowa wariancja)",
                )
                ax.set_yticks([])
                print(f"{nazwa}: brak zwykłej krzywej Gaussa dla wariancji 0.")
            else:
                raise ValueError(f"{nazwa}: niepoprawna wariancja {wariancja}")

            # W Julii zapisano część rzeczywistą A1 i A2,
            # a dla prądów A3 i A4 część urojoną.
            if nazwa in ("A1", "A2"):
                opis_osi_x = rf"$\mathrm{{Re}}[(A_{{{numer}}})_{{nm}}]$"
            else:
                opis_osi_x = rf"$\mathrm{{Im}}[(A_{{{numer}}})_{{nm}}]$"

            ax.set_xlabel(opis_osi_x, fontsize=14)
            ax.set_ylabel(r"$P(x)$", fontsize=14)
            ax.tick_params(labelsize=12)
            ax.grid(True, alpha=0.18)
            ax.legend(
                fontsize=12,
                title=rf"$\mu={mu:.2e},\ \sigma^2={wariancja:.2e}$",
                title_fontsize=11,
            )

            if X_LIM is not None:
                ax.set_xlim(X_LIM)
            if Y_LIM is not None:
                ax.set_ylim(Y_LIM)

        if len(zestaw) == 1:
            osie[0].set_title(tytul, fontsize=14, pad=12)
            fig.tight_layout()
        else:
            fig.suptitle(tytul, fontsize=14, y=0.98)
            fig.tight_layout(rect=(0, 0, 1, 0.95))

        nazwy = "_".join(zestaw)
        plik = FOLDER_WYKRESY / f"hist_{nazwy}_{parametry}_{okna}_{skala}.png"
        fig.savefig(plik, dpi=DPI, bbox_inches="tight")
        print(f"Zapisano: {plik}")

    plt.show()


if __name__ == "__main__":
    main()
