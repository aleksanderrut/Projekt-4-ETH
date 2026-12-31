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

# J2 = 0.0
# G = 0.0
# HBD = 0.0
# REZIM = "non-ETH"

J2 = 1.0
G = 1.0
HBD = 0.1
REZIM = "ETH"

# PARAMETRY UŚREDNIANIA (zgodne z Julią)
E_MIN = -0.1
E_MAX = 0.1
BIN_OMEGA = 0.05

# USTAWIENIA WYKRESÓW
FIGSIZE = (10, 6)
ROZMIAR_PUNKTOW = 10
GRUBOSC_LINII = 2.5
ALPHA_PUNKTOW = 0.75
ROZJASNIENIE = 0.60
DPI = 300

LOG_LOG = True  # True: |omega| i skala log-log; False: omega i skala liniowa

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

    okno_E = f"Emin{E_MIN}_Emax{E_MAX}"
    skala = "loglog" if LOG_LOG else "lin"
    opis_osi_x = r"$|\omega|$" if LOG_LOG else r"$\omega$"

    srednie_wszystkie = {}

    # Cztery osobne wykresy: elementy pozadiagonalne i ich średnia
    for nazwa, kolor in KOLORY.items():
        numer = nazwa[1:]
        plik_dane = FOLDER / f"offdiag_{nazwa}_{parametry}_{okno_E}.data"
        plik_srednia = FOLDER / f"offdiag_srednia_{nazwa}_{parametry}_{okno_E}_bin{BIN_OMEGA}.data"

        dane = np.loadtxt(plik_dane, ndmin=2)
        srednia = np.loadtxt(plik_srednia, ndmin=2)

        omega = dane[:, 0]
        A_nm2 = dane[:, 1]
        omega_srednie = srednia[:, 0]
        A_nm2_srednie = srednia[:, 1]

        if LOG_LOG:
            # Na wykresie log-log nie można umieszczać zerowych współrzędnych.
            omega = np.abs(omega)
            poprawne = (omega > 0) & (A_nm2 > 0)
            omega = omega[poprawne]
            A_nm2 = A_nm2[poprawne]

            # Połączenie okien +omega i -omega, z wagami równymi
            # liczbie elementów w każdym oknie (trzecia kolumna).
            # Okno o środku omega=0 pomijamy tylko na wykresie log-log.
            omega_abs, indeksy = np.unique(
                np.abs(omega_srednie), return_inverse=True
            )
            licznik = srednia[:, 2]
            suma = np.bincount(indeksy, weights=A_nm2_srednie * licznik)
            licznik = np.bincount(indeksy, weights=licznik)

            omega_srednie = omega_abs[omega_abs > 0]
            A_nm2_srednie = (suma / licznik)[omega_abs > 0]

            # NaN pozostawia przerwę w linii, jeśli średnia w oknie wynosi 0.
            A_nm2_srednie = np.where(A_nm2_srednie > 0, A_nm2_srednie, np.nan)

        srednie_wszystkie[nazwa] = (omega_srednie, A_nm2_srednie)

        jasny_kolor = (
            np.array(to_rgb(kolor)) * (1 - ROZJASNIENIE)
            + np.ones(3) * ROZJASNIENIE
        )

        fig, ax = plt.subplots(figsize=FIGSIZE)

        ax.scatter(
            omega, A_nm2,
            s=ROZMIAR_PUNKTOW,
            color=jasny_kolor,
            alpha=ALPHA_PUNKTOW,
            edgecolors="none",
            label=rf"$|(A_{{{numer}}})_{{nm}}|^2$",
            zorder=2,
        )

        ax.plot(
            omega_srednie, A_nm2_srednie,
            color=kolor,
            linewidth=GRUBOSC_LINII,
            label=rf"$\langle |(A_{{{numer}}})_{{nm}}|^2\rangle_\omega$",
            zorder=3,
        )

        if LOG_LOG:
            ax.set_xscale("log")
            ax.set_yscale("log")

        ax.set_xlabel(opis_osi_x, fontsize=14)
        ax.set_ylabel(rf"$|(A_{{{numer}}})_{{nm}}|^2$", fontsize=14)
        ax.set_title(tytul, fontsize=11, pad=12)
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.18)
        ax.legend(fontsize=12)

        if X_LIM is not None:
            ax.set_xlim(X_LIM)
        if Y_LIM is not None:
            ax.set_ylim(Y_LIM)

        fig.tight_layout()
        plik = FOLDER_WYKRESY / f"offdiag_{nazwa}_{parametry}_{okno_E}_bin{BIN_OMEGA}_{skala}.png"
        fig.savefig(plik, dpi=DPI, bbox_inches="tight")
        print(f"Zapisano: {plik}")

    # Piąty wykres: wszystkie cztery średnie
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for nazwa, kolor in KOLORY.items():
        numer = nazwa[1:]
        omega_srednie, A_nm2_srednie = srednie_wszystkie[nazwa]

        ax.plot(
            omega_srednie, A_nm2_srednie,
            color=kolor,
            linewidth=GRUBOSC_LINII,
            label=rf"$\langle |(A_{{{numer}}})_{{nm}}|^2\rangle_\omega$",
        )

    if LOG_LOG:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_xlabel(opis_osi_x, fontsize=14)
    ax.set_ylabel(r"$\langle |A_{nm}|^2\rangle_\omega$", fontsize=14)
    ax.set_title(tytul, fontsize=11, pad=12)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.18)
    ax.legend(fontsize=12)

    if X_LIM is not None:
        ax.set_xlim(X_LIM)
    if Y_LIM is not None:
        ax.set_ylim(Y_LIM)

    fig.tight_layout()
    plik = FOLDER_WYKRESY / f"offdiag_srednie_A1_A2_A3_A4_{parametry}_{okno_E}_bin{BIN_OMEGA}_{skala}.png"
    fig.savefig(plik, dpi=DPI, bbox_inches="tight")
    print(f"Zapisano: {plik}")

    plt.show()


if __name__ == "__main__":
    main()
