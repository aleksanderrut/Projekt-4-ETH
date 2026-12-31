from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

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

# PARAMETRY UŚREDNIANIA (zgodne z Julią)
E_MIN = -0.1
E_MAX = 0.1
BIN_OMEGA = 0.05

# USTAWIENIA WYKRESÓW
FIGSIZE = (10, 8)
GRUBOSC_LINII = 2.5
DPI = 300

LOG_Y = False

X_LIM = None
Y_LIM_GAMMA = None
Y_LIM_K = None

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

    okno_E = f"Emin{E_MIN}_Emax{E_MAX}"
    skala = "logy" if LOG_Y else "lin"

    statystyki = {}

    # Wczytanie Gamma i K zapisanych przez Julię
    for nazwa in KOLORY:
        plik_dane = FOLDER / f"Gamma_K_{nazwa}_{parametry}_{okno_E}_bin{BIN_OMEGA}.data"
        dane = np.loadtxt(plik_dane, ndmin=2)

        # Przywrócenie ewentualnych pustych okien jako NaN,
        # aby linie nie łączyły się przez brakujące dane.
        indeksy = np.rint(dane[:, 0] / BIN_OMEGA).astype(int)
        indeks_min = indeksy.min()
        indeks_max = indeksy.max()

        omega = np.arange(indeks_min, indeks_max + 1) * BIN_OMEGA
        gamma = np.full(len(omega), np.nan)
        K = np.full(len(omega), np.nan)

        gamma[indeksy - indeks_min] = dane[:, 1]
        K[indeksy - indeks_min] = dane[:, 2]

        statystyki[nazwa] = (omega, gamma, K)

    # Cztery osobne wykresy i piąty ze wszystkimi obserwablami
    zestawy = [(nazwa,) for nazwa in KOLORY]
    zestawy.append(tuple(KOLORY))

    for zestaw in zestawy:
        fig, (ax_gamma, ax_K) = plt.subplots(
            2, 1, figsize=FIGSIZE, sharex=True
        )

        for nazwa in zestaw:
            numer = nazwa[1:]
            kolor = KOLORY[nazwa]
            omega, gamma, K = statystyki[nazwa]

            # Górny panel: Gamma, dolny panel: K
            for ax, wartosci in [(ax_gamma, gamma), (ax_K, K)]:
                ax.plot(
                    omega, wartosci,
                    color=kolor,
                    linewidth=GRUBOSC_LINII,
                    label=rf"$A_{{{numer}}}$",
                    zorder=3,
                )

                # Izolowane, poprawne wartości (np. dla zachowanego A4)
                # zaznaczamy punktem, ponieważ sama linia ich nie pokaże.
                poprawne = np.isfinite(wartosci)
                lewy = np.r_[False, poprawne[:-1]]
                prawy = np.r_[poprawne[1:], False]
                izolowane = poprawne & ~lewy & ~prawy

                ax.scatter(
                    omega[izolowane], wartosci[izolowane],
                    color=kolor, s=22, zorder=4,
                )

        # Przewidywania RMT dla rzeczywistego rozkładu Gaussa
        ax_gamma.axhline(
            np.pi / 2,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=r"$\Gamma_{\mathrm{RMT}}=\pi/2$",
        )

        ax_K.axhline(
            3,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=r"$K_{\mathrm{RMT}}=3$",
        )

        ax_gamma.set_ylabel(r"$\Gamma(\omega)$", fontsize=14)
        ax_K.set_ylabel(r"$K(\omega)$", fontsize=14)
        ax_K.set_xlabel(r"$\omega$", fontsize=14)

        for ax in (ax_gamma, ax_K):
            if LOG_Y:
                ax.set_yscale("log")

            ax.tick_params(labelsize=12)
            ax.grid(True, alpha=0.18)
            ax.legend(fontsize=12)

            if X_LIM is not None:
                ax.set_xlim(X_LIM)

        if Y_LIM_GAMMA is not None:
            ax_gamma.set_ylim(Y_LIM_GAMMA)

        if Y_LIM_K is not None:
            ax_K.set_ylim(Y_LIM_K)

        fig.suptitle(tytul, fontsize=14, y=0.98)
        fig.tight_layout(rect=(0, 0, 1, 0.96))

        nazwy = "_".join(zestaw)
        plik = FOLDER_WYKRESY / f"Gamma_K_{nazwy}_{parametry}_{okno_E}_bin{BIN_OMEGA}_{skala}.png"
        fig.savefig(plik, dpi=DPI, bbox_inches="tight")
        print(f"Zapisano: {plik}")

    plt.show()


if __name__ == "__main__":
    main()
