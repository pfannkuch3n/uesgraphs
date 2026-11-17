"""Tests für die DN-/Kurven-Tabellen hinter dem ζ-Katalog.

Die Tabellen kommen aus digitalisierten Diagrammen. Zwei Dinge müssen deshalb
hart sitzen: es wird **nie extrapoliert** (ausserhalb des Stützbereichs wird
geklemmt), und ein fehlender Wert darf nicht still zu ζ = 0 werden.
"""

import logging

import networkx as nx
import pytest
from shapely.geometry import Point

from uesgraphs import fittings_tables
from uesgraphs.fittings import (
    _kante_dn,
    _zeta,
    apply_fittings,
    hat_zeta,
    lade_katalog,
)

LOGGER = logging.getLogger("test_fittings_tables")


@pytest.fixture(autouse=True)
def _cache_leer():
    """Jeder Test liest seine eigenen CSVs — sonst gewinnt der Cache."""
    fittings_tables.cache_leeren()
    yield
    fittings_tables.cache_leeren()


@pytest.fixture
def dn_csv(tmp_path):
    p = tmp_path / "zeta_ventil.csv"
    p.write_text(
        "# Quelle: Testtabelle\nDN,zeta\n25,5.9\n50,3.7\n100,4.9\n200,5.5\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def kurve_csv(tmp_path):
    p = tmp_path / "zeta_bogen.csv"
    p.write_text(
        "R_D,90_rau,90_glatt\n"
        "1.0,0.51,0.21\n"
        "1.5,0.381,0.168\n"
        "2.0,0.30,0.14\n",
        encoding="utf-8",
    )
    return p


# -- DN-Tabelle --------------------------------------------------------------

def test_dn_stuetzstelle_exakt(dn_csv):
    assert fittings_tables.zeta_aus_dn(dn_csv, 50) == pytest.approx(3.7)
    assert fittings_tables.zeta_aus_dn(dn_csv, 200) == pytest.approx(5.5)


def test_dn_zwischen_stuetzstellen_interpoliert(dn_csv):
    # DN75 liegt mittig zwischen 50 (3.7) und 100 (4.9)
    assert fittings_tables.zeta_aus_dn(dn_csv, 75) == pytest.approx(4.3)


def test_dn_ausserhalb_wird_geklemmt_nicht_extrapoliert(dn_csv, caplog):
    with caplog.at_level(logging.WARNING):
        klein = fittings_tables.zeta_aus_dn(dn_csv, 10, logger=LOGGER)
        gross = fittings_tables.zeta_aus_dn(dn_csv, 500, logger=LOGGER)
    assert klein == pytest.approx(5.9)   # Randwert DN25, nicht darüber hinaus
    assert gross == pytest.approx(5.5)   # Randwert DN200
    assert "geklemmt" in caplog.text


def test_dn_warnung_nur_einmal_je_wert(dn_csv, caplog):
    with caplog.at_level(logging.WARNING):
        for _ in range(5):
            fittings_tables.zeta_aus_dn(dn_csv, 500, logger=LOGGER)
    assert caplog.text.count("geklemmt") == 1


def test_dn_praefix_wird_verstanden(dn_csv):
    assert fittings_tables.zeta_aus_dn(dn_csv, "DN50") == pytest.approx(3.7)


def test_ohne_dn_kommt_none(dn_csv):
    assert fittings_tables.zeta_aus_dn(dn_csv, None) is None


def test_fehlende_datei_wirft(tmp_path):
    with pytest.raises(FileNotFoundError):
        fittings_tables.zeta_aus_dn(tmp_path / "gibtsnicht.csv", 50)


def test_fehlende_spalte_wirft(dn_csv):
    with pytest.raises(ValueError, match="Spalte"):
        fittings_tables.zeta_aus_dn(dn_csv, 50, spalte="xi")


# -- Kurven-Tabelle ----------------------------------------------------------

def test_kurve_mittelt_ueber_spalten(kurve_csv):
    # (0.381 + 0.168) / 2 — der Bogen-Sollwert des Projekts
    wert = fittings_tables.zeta_aus_kurve(
        kurve_csv, r_d=1.5, spalten=["90_rau", "90_glatt"]
    )
    assert wert == pytest.approx(0.2745)


def test_kurve_einzelspalte_ist_das_band(kurve_csv):
    rau = fittings_tables.zeta_aus_kurve(kurve_csv, r_d=1.5, spalten=["90_rau"])
    glatt = fittings_tables.zeta_aus_kurve(kurve_csv, r_d=1.5, spalten=["90_glatt"])
    assert rau == pytest.approx(0.381)
    assert glatt == pytest.approx(0.168)


def test_kurve_interpoliert_zwischen_zeilen(kurve_csv):
    wert = fittings_tables.zeta_aus_kurve(kurve_csv, r_d=1.75, spalten=["90_rau"])
    assert wert == pytest.approx((0.381 + 0.30) / 2)


def test_kurve_unter_r_d_eins_warnt(kurve_csv, caplog):
    with caplog.at_level(logging.WARNING):
        fittings_tables.zeta_aus_kurve(
            kurve_csv, r_d=0.5, spalten=["90_rau"], logger=LOGGER
        )
    # Unter R/D = 1 ist die Tabelle nur die Fortschreibung des Digitalisierers.
    assert "nicht belegt" in caplog.text


def test_kurve_ohne_spalten_wirft(kurve_csv):
    with pytest.raises(ValueError, match="keine Spalte"):
        fittings_tables.zeta_aus_kurve(kurve_csv, r_d=1.5, spalten=[])


def test_kurve_unbekannte_spalte_wirft(kurve_csv):
    with pytest.raises(ValueError, match="fehlen"):
        fittings_tables.zeta_aus_kurve(kurve_csv, r_d=1.5, spalten=["45_rau"])


def test_unbekannte_art_wirft(dn_csv):
    with pytest.raises(ValueError, match="Tabellenart"):
        fittings_tables.zeta_aus_tabelle({"art": "quatsch", "datei": str(dn_csv)})


# -- Katalog-Anbindung -------------------------------------------------------

def _katalog_toml(tmp_path, dn_csv, kurve_csv):
    """Katalog, der die CSVs relativ zu sich referenziert (wie im Projekt)."""
    unter = tmp_path / "konfig"
    unter.mkdir()
    p = unter / "fittings_katalog.toml"
    p.write_text(
        "[absperrventil]\n"
        'quelle = "Testtabelle"\n'
        "[absperrventil.tabelle]\n"
        'art = "zeta_dn"\n'
        f'datei = "../{dn_csv.name}"\n'
        "\n"
        "[bogen]\n"
        'quelle = "Testkurve"\n'
        "[bogen.tabelle]\n"
        'art = "kurve_rd"\n'
        f'datei = "../{kurve_csv.name}"\n'
        "r_d = 1.5\n"
        'spalten = ["90_rau", "90_glatt"]\n'
        "\n"
        # Neuer Typ, den KATALOG nicht kennt: hier gibt es KEINEN eingebauten
        # Skalar, der als Rückfall einspringen könnte.
        "[u_bogen]\n"
        'quelle = "Testtabelle"\n'
        "[u_bogen.tabelle]\n"
        'art = "zeta_dn"\n'
        f'datei = "../{dn_csv.name}"\n',
        encoding="utf-8",
    )
    return p


def test_katalog_loest_relative_pfade_auf(tmp_path, dn_csv, kurve_csv):
    kat = lade_katalog(_katalog_toml(tmp_path, dn_csv, kurve_csv))
    # Pfad ist relativ zur TOML angegeben, im Katalog steht er absolut.
    assert kat["absperrventil"]["tabelle"]["datei"] == str(dn_csv.resolve())
    assert _zeta(kat, "absperrventil", dn=50) == pytest.approx(3.7)
    assert _zeta(kat, "bogen") == pytest.approx(0.2745)


def test_katalog_ohne_datei_wirft(tmp_path):
    p = tmp_path / "fittings_katalog.toml"
    p.write_text("[bogen]\n[bogen.tabelle]\nart = \"zeta_dn\"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="datei"):
        lade_katalog(p)


def test_hat_zeta_kennt_tabellen(tmp_path, dn_csv, kurve_csv):
    kat = lade_katalog(_katalog_toml(tmp_path, dn_csv, kurve_csv))
    # Ein Tabellen-Eintrag ohne eingebauten Skalar hat kein festes 'zeta' und
    # wuerde von der alten Pruefung (zeta is None) faelschlich als unbekannter
    # Typ verworfen.
    assert kat["u_bogen"].get("zeta") is None
    assert hat_zeta(kat, "u_bogen")
    # Ein bekannter Typ behaelt seinen eingebauten Skalar NEBEN der Tabelle —
    # das ist der Rueckfall, wenn eine Kante keine Nennweite traegt.
    assert kat["absperrventil"]["zeta"] == pytest.approx(4.0)
    assert hat_zeta(kat, "absperrventil")
    assert hat_zeta(kat, "t_abzweig")          # Skalar
    assert not hat_zeta(kat, "querschnittssprung")  # wird gerechnet
    assert not hat_zeta(kat, "tippfehler")


def test_zeta_faellt_ohne_dn_auf_skalar_zurueck(tmp_path, dn_csv, kurve_csv):
    kat = lade_katalog(_katalog_toml(tmp_path, dn_csv, kurve_csv))
    kat["absperrventil"]["zeta"] = 4.0     # eingebauter Skalar bleibt daneben
    bericht = {}
    wert = _zeta(kat, "absperrventil", dn=None, bericht=bericht)
    assert wert == pytest.approx(4.0)
    assert bericht["ohne_dn"]["absperrventil"] == 1


def test_zeta_ohne_dn_und_ohne_skalar_wird_gemeldet(tmp_path, dn_csv, kurve_csv):
    kat = lade_katalog(_katalog_toml(tmp_path, dn_csv, kurve_csv))
    bericht = {}
    # u_bogen kennt KATALOG nicht, es gibt also keinen Skalar als Rueckfall.
    wert = _zeta(kat, "u_bogen", dn=None, bericht=bericht)
    # 0.0 ist der letzte Ausweg — aber er wird gezaehlt, nicht verschwiegen.
    assert wert == 0.0
    assert bericht["ohne_wert"]["u_bogen"] == 1


# -- am Graphen --------------------------------------------------------------

def test_kante_dn_nimmt_nominal_vor_durchmesser():
    assert _kante_dn({"DN": 100, "diameter": 0.1094}) == (100, "DN")


def test_kante_dn_faellt_auf_durchmesser_zurueck():
    # Ohne nominale Nennweite ist der Innendurchmesser in mm die Groessenachse.
    assert _kante_dn({"diameter": 0.0545}) == (54, "diameter")
    assert _kante_dn({"length": 10.0}) == (None, None)


def test_bogen_am_graphen_bekommt_tabellenwert(tmp_path, dn_csv, kurve_csv):
    """Grad-2-Knick mit DN-Wechsel-freien Kanten: ζ = 0.2745, halbe-halbe."""
    g = nx.Graph()
    for name, (x, y) in (("A", (-10.0, 0.0)), ("M", (0.0, 0.0)), ("B", (0.0, 10.0))):
        g.add_node(name, position=Point(x, y), node_type="network_heating")
    g.add_edge("M", "A", DN=100, diameter=0.1, length=10.0)
    g.add_edge("M", "B", DN=100, diameter=0.1, length=10.0)

    kat = lade_katalog(_katalog_toml(tmp_path, dn_csv, kurve_csv))
    apply_fittings(g, katalog=kat, logger=LOGGER)

    assert g.nodes["M"]["formteile"] == {"bogen": 1}
    summe = sum(g.edges[u, v]["sum_zetas"] for u, v in g.edges())
    assert summe == pytest.approx(0.2745)
    # Vertrag: sum_zetas == Σ anzahl * zeta, auch mit aufgelösten Tabellenwerten
    for u, v, d in g.edges(data=True):
        aus_herkunft = sum(h["anzahl"] * h["zeta"] for h in d["zeta_herkunft"])
        assert d["sum_zetas"] == pytest.approx(aus_herkunft)


def test_hausanschluss_ventil_nach_dn(tmp_path, dn_csv, kurve_csv):
    """Erfasstes Kantenventil schlägt über die DN der Kante nach."""
    g = nx.Graph()
    g.add_node("N", position=Point(0.0, 0.0), node_type="network_heating")
    g.add_node("H", position=Point(0.0, 5.0), node_type="building")
    g.add_edge("N", "H", DN=50, diameter=0.0545, length=5.0)

    kat = lade_katalog(_katalog_toml(tmp_path, dn_csv, kurve_csv))
    manual = {"knoten": {}, "kanten": {"N->H": {"absperrventil": 2,
                                                "quelle": "plan"}}}
    apply_fittings(g, katalog=kat, manual=manual, logger=LOGGER)

    d = g.edges["N", "H"]
    ventil = [h for h in d["zeta_herkunft"] if h["typ"] == "absperrventil"]
    assert len(ventil) == 1
    assert ventil[0]["anzahl"] == 2
    assert ventil[0]["zeta"] == pytest.approx(3.7)   # DN50 aus der Tabelle
    assert d["zeta_quelle"] == "plan"
