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

# J2 = 0.0
# G = 0.0
# HBD = 0.0
# REZIM = "non-ETH"  # zmień na "ETH" dla zaburzonego modelu

J2 = 1.0
G = 1.0
HBD = 0.1
REZIM = "ETH"  # zmień na "ETH" dla zaburzonego modelu

MAG = -2.5
PBC = True

BIN_E = 0.02

# USTAWIENIA WYKRESÓW
FIGSIZE = (10, 6)
ROZMIAR_PUNKTOW = 10
GRUBOSC_LINII = 2.5
ALPHA_PUNKTOW = 0.75
ROZJASNIENIE = 0.60
DPI = 300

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

    # Nazwy zgodne z zapisem w Julii (true/false małymi literami)
    parametry = (
        f"L{L}_J{J}_Delta{DELTA}_J2{J2}_g{G}"
        f"_hbd{HBD}_mag{MAG}_PBC{str(PBC).lower()}"
    )

    # Reżim i parametry w jednej linii
    tytul = (
        f"Reżim {REZIM}: "
        rf"$L={L},\ J={J},\ \Delta={DELTA},\ J_2={J2},\ "
        rf"g={G},\ h_{{bd}}={HBD},\ S^z_{{\mathrm{{tot}}}}={MAG},\ $"
        f"{'PBC' if PBC else 'OBC'}"
    )

    srednie_wszystkie = {}

    # Cztery osobne wykresy: punkty i średnia mikrokanoniczna
    for nazwa, kolor in KOLORY.items():
        numer = nazwa[1:]
        plik_diag = FOLDER / f"diag_{nazwa}_{parametry}.data"
        plik_srednia = FOLDER / f"diag_srednia_{nazwa}_{parametry}_bin{BIN_E}.data"

        dane = np.loadtxt(plik_diag, ndmin=2)
        srednia = np.loadtxt(plik_srednia, ndmin=2)
        srednie_wszystkie[nazwa] = srednia

        # Jaśniejszy odcień koloru linii
        jasny_kolor = (
            np.array(to_rgb(kolor)) * (1 - ROZJASNIENIE)
            + np.ones(3) * ROZJASNIENIE
        )

        fig, ax = plt.subplots(figsize=FIGSIZE)

        ax.scatter(
            dane[:, 0], dane[:, 1],
            s=ROZMIAR_PUNKTOW,
            color=jasny_kolor,
            alpha=ALPHA_PUNKTOW,
            edgecolors="none",
            label=rf"$(A_{{{numer}}})_{{nn}}$",
            zorder=2,
        )

        ax.plot(
            srednia[:, 0], srednia[:, 1],
            color=kolor,
            linewidth=GRUBOSC_LINII,
            label=rf"$\overline{{A}}_{{{numer}}}(E)$",
            zorder=3,
        )

        ax.set_xlabel(r"$E_n/L$", fontsize=14)
        ax.set_ylabel(rf"$(A_{{{numer}}})_{{nn}}$", fontsize=14)
        ax.set_title(tytul, fontsize=11, pad=12)
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.18)
        ax.legend(fontsize=12)

        if X_LIM is not None:
            ax.set_xlim(X_LIM)
        if Y_LIM is not None:
            ax.set_ylim(Y_LIM)

        fig.tight_layout()
        plik = FOLDER_WYKRESY / f"diag_{nazwa}_{parametry}_bin{BIN_E}.png"
        fig.savefig(plik, dpi=DPI, bbox_inches="tight")
        print(f"Zapisano: {plik}")

    # Piąty wykres: wszystkie cztery średnie mikrokanoniczne
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for nazwa, kolor in KOLORY.items():
        numer = nazwa[1:]
        srednia = srednie_wszystkie[nazwa]

        ax.plot(
            srednia[:, 0], srednia[:, 1],
            color=kolor,
            linewidth=GRUBOSC_LINII,
            label=rf"$\overline{{A}}_{{{numer}}}(E)$",
        )

    ax.set_xlabel(r"$E_n/L$", fontsize=14)
    ax.set_ylabel(r"$\overline{A}(E)$", fontsize=14)
    ax.set_title(tytul, fontsize=11, pad=12)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.18)
    ax.legend(fontsize=12)

    if X_LIM is not None:
        ax.set_xlim(X_LIM)
    if Y_LIM is not None:
        ax.set_ylim(Y_LIM)

    fig.tight_layout()
    plik = FOLDER_WYKRESY / f"diag_srednie_A1_A2_A3_A4_{parametry}_bin{BIN_E}.png"
    fig.savefig(plik, dpi=DPI, bbox_inches="tight")
    print(f"Zapisano: {plik}")

    plt.show()


if __name__ == "__main__":
    main()
