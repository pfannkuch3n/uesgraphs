"""ζ aus den digitalisierten Einbauten-Diagrammen nachschlagen.

Der Katalog in :mod:`uesgraphs.fittings` kennt je Formteil **einen** Wert. Die
aus Recknagel-/DIN-Diagrammen digitalisierten Tabellen sind dagegen
Kennlinien — ζ hängt an der Nennweite (Absperrventil, Schieber) oder am
Krümmungsverhältnis R/D (Bogen). Dieses Modul löst so eine Tabelle zu einer Zahl
auf; verdrahtet wird es über den ``tabelle``-Block eines Katalogeintrags
(siehe ``fittings.lade_katalog``).

Zwei Tabellenarten:

* ``zeta_dn``  — eine Zeile je Nennweite, Spalte ``zeta``. Nachgeschlagen wird
  über die DN der Kante, linear interpoliert.
* ``kurve_rd`` — eine Zeile je R/D, je Bauform eine Spalte. Nachgeschlagen wird
  bei einem **festgelegten** R/D über die angegebenen Spalten, gemittelt.

**Nie extrapolieren.** Ausserhalb des Stützbereichs wird auf den Randwert
geklemmt und einmal je Tabelle und Wert gewarnt — ein stilles Fortschreiben der
Kurve würde eine Zahl erfinden, die in der Quelle nicht steht.

Die DN-Normalisierung und das CSV-Lesen kommen aus
:mod:`uesgraphs.heatnetsim.pipe_specs`, damit ``'DN200'`` / ``'200'`` / ``200``
überall gleich verstanden werden.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from uesgraphs.heatnetsim.pipe_specs import _parse_dn, _read_pipe_specs

#: Unter diesem R/D ist ``zeta_bogenwinkel.csv`` nur noch die lineare
#: Fortschreibung des Digitalisierers (flacher Verlauf), nicht mehr die Quelle.
#: Wer darunter nachschlägt, bekommt eine Warnung — R/D darf keine freie
#: Kalibrierachse werden.
R_D_MINDEST = 1.0

#: Erlaubte Werte für ``tabelle.art`` im Katalog.
ARTEN = ("zeta_dn", "kurve_rd")

#: Standard-Achsenspalte der Kurventabellen.
ACHSE_KURVE = "R_D"

# Tabellen werden je Pfad einmal gelesen. apply_fittings läuft über jeden Knoten,
# ein CSV-Zugriff je Formteil wäre sonst tausendfach.
_CACHE = {}

# Damit eine geklemmte Nennweite einmal auffällt und nicht je Knoten erneut.
_GEWARNT = set()


def cache_leeren():
    """Leert Tabellen- und Warnungs-Cache. Für Tests und geänderte CSVs."""
    _CACHE.clear()
    _GEWARNT.clear()


def _warne_einmal(logger, schluessel, text, *args):
    if schluessel in _GEWARNT:
        return
    _GEWARNT.add(schluessel)
    if logger is not None:
        logger.warning(text, *args)


def lade_tabelle(pfad, art, logger=None):
    """Liest eine Einbauten-Tabelle und legt sie in den Cache.

    Parameters
    ----------
    pfad : str oder Path
        CSV mit ``#``-Kopfzeilen als Quellenangabe.
    art : str
        ``"zeta_dn"`` → über die Nennweite indiziert (via
        ``pipe_specs._read_pipe_specs``, also mit DN-Normalisierung und
        Dubletten-Warnung). ``"kurve_rd"`` → rohe Tabelle, Achse bleibt Spalte.

    Returns
    -------
    pandas.DataFrame
    """
    pfad = Path(pfad)
    schluessel = (str(pfad.resolve()), art)
    if schluessel in _CACHE:
        return _CACHE[schluessel]

    if not pfad.is_file():
        raise FileNotFoundError(f"Einbauten-Tabelle nicht gefunden: {pfad}")
    if logger is None:
        logger = set_up_logger()

    if art == "zeta_dn":
        df = _read_pipe_specs(pfad, dn_column="DN", logger=logger).sort_index()
    elif art == "kurve_rd":
        df = pd.read_csv(pfad, comment="#")
    else:
        raise ValueError(
            f"Unbekannte Tabellenart {art!r} für {pfad}; erlaubt: {ARTEN}."
        )

    if df.empty:
        raise ValueError(f"Einbauten-Tabelle ohne Zeilen: {pfad}")

    _CACHE[schluessel] = df
    logger.info("Einbauten-Tabelle gelesen: %s (%d Zeilen, art=%s).",
                pfad, len(df), art)
    return df


def set_up_logger():
    """Stiller Fallback-Logger, damit das Modul ohne Aufrufer-Logger läuft."""
    return logging.getLogger(__name__)


def zeta_aus_dn(pfad, dn, *, spalte="zeta", logger=None):
    """ζ bei einer Nennweite, linear interpoliert, an den Rändern geklemmt.

    Parameters
    ----------
    pfad : str oder Path
    dn : int, str oder None
        Nennweite der Kante. ``None`` → ``None`` als Ergebnis; der Aufrufer
        entscheidet über den Rückfall (siehe ``fittings._zeta``).
    spalte : str, default ``"zeta"``

    Returns
    -------
    float oder None
    """
    dn = _parse_dn(dn)
    if dn is None:
        return None

    df = lade_tabelle(pfad, "zeta_dn", logger=logger)
    if spalte not in df.columns:
        raise ValueError(
            f"Spalte '{spalte}' fehlt in {pfad}; vorhanden: {list(df.columns)}."
        )

    stuetzen = df.index.to_numpy(dtype=float)
    werte = df[spalte].to_numpy(dtype=float)
    if len(stuetzen) == 1:
        return float(werte[0])

    if dn < stuetzen.min() or dn > stuetzen.max():
        _warne_einmal(
            logger, (str(pfad), "dn", dn),
            "DN %s liegt ausserhalb von %s (DN %g…%g) — auf den Randwert "
            "geklemmt, nicht extrapoliert.",
            dn, Path(pfad).name, stuetzen.min(), stuetzen.max(),
        )

    # np.interp klemmt an den Rändern von sich aus — genau das ist gewollt.
    return float(np.interp(float(dn), stuetzen, werte))


def zeta_aus_kurve(pfad, *, r_d, spalten, achse=ACHSE_KURVE, logger=None):
    """ζ bei einem R/D, gemittelt über die angegebenen Spalten.

    Mehrere Spalten heissen: die Bauform ist nicht bekannt und wir nehmen den
    Mittelwert der in Frage kommenden Kurven (z.B. rau und glatt). Die
    Einzelkurven bleiben als eigene Variante nachschlagbar.

    Parameters
    ----------
    pfad : str oder Path
    r_d : float
        Krümmungsverhältnis. Unter :data:`R_D_MINDEST` wird gewarnt.
    spalten : Sequenz von str
        Mindestens eine Spalte, z.B. ``["90_rau", "90_glatt"]``.
    achse : str, default ``"R_D"``

    Returns
    -------
    float
    """
    spalten = [str(s) for s in (spalten or [])]
    if not spalten:
        raise ValueError(f"Für {pfad} ist keine Spalte angegeben (tabelle.spalten).")

    df = lade_tabelle(pfad, "kurve_rd", logger=logger)
    if achse not in df.columns:
        raise ValueError(
            f"Achsenspalte '{achse}' fehlt in {pfad}; vorhanden: {list(df.columns)}."
        )
    fehlend = [s for s in spalten if s not in df.columns]
    if fehlend:
        raise ValueError(
            f"Spalten {fehlend} fehlen in {pfad}; vorhanden: {list(df.columns)}."
        )

    r_d = float(r_d)
    if r_d < R_D_MINDEST:
        _warne_einmal(
            logger, (str(pfad), "r_d", r_d),
            "R/D = %g liegt unter %g. In %s ist der Bereich darunter nur die "
            "lineare Fortschreibung des Digitalisierers, keine Quelle — der "
            "Wert ist nicht belegt.",
            r_d, R_D_MINDEST, Path(pfad).name,
        )

    df = df.sort_values(achse)
    x = df[achse].to_numpy(dtype=float)
    if r_d < x.min() or r_d > x.max():
        _warne_einmal(
            logger, (str(pfad), "r_d_rand", r_d),
            "R/D = %g liegt ausserhalb von %s (%g…%g) — auf den Randwert "
            "geklemmt, nicht extrapoliert.",
            r_d, Path(pfad).name, x.min(), x.max(),
        )

    einzeln = [float(np.interp(r_d, x, df[s].to_numpy(dtype=float)))
               for s in spalten]
    return float(sum(einzeln) / len(einzeln))


def zeta_aus_tabelle(tabelle, *, dn=None, logger=None):
    """Löst den ``tabelle``-Block eines Katalogeintrags zu einer Zahl auf.

    Parameters
    ----------
    tabelle : dict
        ``{"art": …, "datei": …}`` plus je Art:
        ``zeta_dn`` → optional ``spalte``;
        ``kurve_rd`` → ``r_d``, ``spalten``, optional ``achse``.
        ``datei`` muss bereits ein auflösbarer Pfad sein — ``lade_katalog``
        rechnet die im TOML relativ angegebenen Pfade vorher aus.
    dn : int, str oder None
        Nennweite der Kante. Wird von ``kurve_rd`` nicht gebraucht.

    Returns
    -------
    float oder None
        ``None`` nur, wenn eine ``zeta_dn``-Tabelle ohne DN gefragt wird.
    """
    art = str(tabelle.get("art") or "").strip()
    datei = tabelle.get("datei")
    if not datei:
        raise ValueError(f"Tabellen-Block ohne 'datei': {tabelle!r}.")

    if art == "zeta_dn":
        return zeta_aus_dn(datei, dn,
                           spalte=str(tabelle.get("spalte") or "zeta"),
                           logger=logger)
    if art == "kurve_rd":
        if "r_d" not in tabelle:
            raise ValueError(f"'kurve_rd' braucht 'r_d': {tabelle!r}.")
        return zeta_aus_kurve(datei, r_d=tabelle["r_d"],
                              spalten=tabelle.get("spalten"),
                              achse=str(tabelle.get("achse") or ACHSE_KURVE),
                              logger=logger)
    raise ValueError(f"Unbekannte Tabellenart {art!r}; erlaubt: {ARTEN}.")
