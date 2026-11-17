"""Hydraulics-only pandapipes builder for pressure-drop (uncertainty) studies.

Lean alternative to :mod:`systemmodelheating`: no thermal model, no Excel
setup, no demand-to-massflow conversion. Consumers are `flow_control`
components fed with prescribed mass flows (e.g. measured volume flows), the
network is solved with ``pp.pipeflow(mode="hydraulics")`` per timestep.

Topology conventions match :class:`SystemModelHeating`: every uesgraph node
becomes two junctions (supply/return), every edge two pipes. Pipe geometry
reuses ``find_pipe_parameter`` (diameter snap to standard sizes) and
``estimate_xi`` (fittings heuristic).

The ``k_factor``/``d_factor``/``zeta_factor`` arguments scale roughness,
inner diameter and loss coefficient globally for parameter studies.
"""

import logging

import numpy as np
import pandas as pd
import pandapipes as pp

from .systemmodelheating import SystemModelHeating

# flow_control with exactly 0 kg/s can upset the hydraulic solver; clamp to a
# value that is hydraulically negligible for DN20+ pipes.
MDOT_MIN_KG_S = 1e-4

logger = logging.getLogger(__name__)


def _zeta_fallback_wert(zeta_fallback, length):
    """Löst ``zeta_fallback`` für eine Kante auf. Siehe build_hydraulic_net.

    Ein unbekannter Wert wird nicht stillschweigend als 0 behandelt — genau
    dieses stille Verhalten soll der Parameter ja abschaffen.
    """
    if zeta_fallback is None:
        return 0.0
    if zeta_fallback == "estimate_xi":
        return SystemModelHeating.estimate_xi(length)
    try:
        return float(zeta_fallback)
    except (TypeError, ValueError):
        raise ValueError(
            f"zeta_fallback={zeta_fallback!r} ist weder 'estimate_xi', None "
            f"noch eine Zahl."
        ) from None


def build_hydraulic_net(
    uesgraph,
    p_flow_bar=2.3,
    plift_bar=0.3,
    t_supply_k=273.15 + 90.0,
    t_return_k=273.15 + 60.0,
    k_factor=1.0,
    d_factor=1.0,
    zeta_factor=1.0,
    default_k_mm=0.075,
    zeta_fallback="estimate_xi",
):
    """Builds a hydraulics-only pandapipes net from a uesgraph.

    Parameters
    ----------
    uesgraph : uesgraphs.UESGraph
        Graph with one heating network. Edge attributes used: ``length`` [m],
        ``diameter`` [m] (snapped to standard sizes), optional ``roughness``
        [mm] and ``pipeID``. The supply is the building node with
        ``is_supply_heating``.
    p_flow_bar, plift_bar : float
        Pressure level and lift of the circulation pump at the supply node.
    t_supply_k, t_return_k : float
        Fluid temperatures of supply/return junctions — hydraulically only
        relevant through density/viscosity.
    k_factor, d_factor, zeta_factor : float
        Global multipliers on roughness, inner diameter and loss coefficient.
    default_k_mm : float
        Roughness fallback for edges without a ``roughness`` attribute.
    zeta_fallback : {"estimate_xi", None} or float, default "estimate_xi"
        What to use for edges that carry no ``sum_zetas``, i.e. whose fittings
        have never been counted.

        * ``"estimate_xi"`` — the old length heuristic (4 bends per 25 m,
          2 tees, 2 gate valves). Kept as the default so existing studies keep
          producing the same numbers.
        * ``None`` or ``0`` — no local losses. Honest when the fittings *have*
          been counted elsewhere: an edge without counted fittings then really
          has none, instead of silently receiving an invented number.
        * a float — that constant for every uncounted edge.

        Whenever the fallback is actually used, a warning names how many edges
        it hit. The point of the parameter is that this decision stops being
        invisible: a graph without :mod:`uesgraphs.fittings` used to get
        heuristic zetas without saying so.

    Returns
    -------
    net : pandapipes net
    consumers : dict
        ``{building_name: {"node", "fc", "supply_junction", "return_junction"}}``
    pipes : pandas.DataFrame
        One row per pipe pair with ``pipe_supply``/``pipe_return`` indices and
        the uesgraph edge ``(u, v)``.
    """
    net = pp.create_empty_network(fluid="water")

    junctions = {}
    supply_node = None
    building_nodes = {}
    for node, nd in uesgraph.nodes(data=True):
        pos = nd.get("position")
        xy = (pos.x, pos.y) if pos is not None else (0.0, 0.0)
        j_supply = pp.create_junction(
            net, pn_bar=p_flow_bar, tfluid_k=t_supply_k, name=f"{node}0",
            geodata=xy, position_x=xy[0], position_y=xy[1],
        )
        j_return = pp.create_junction(
            net, pn_bar=p_flow_bar - plift_bar, tfluid_k=t_return_k,
            name=f"{node}1", geodata=xy, position_x=xy[0], position_y=xy[1],
        )
        junctions[node] = (j_supply, j_return)
        if nd.get("node_type") == "building":
            if nd.get("is_supply_heating", False):
                if supply_node is not None:
                    raise ValueError(
                        "Mehrere Supply-Knoten gefunden — hydraulics.py "
                        "unterstützt aktuell genau einen."
                    )
                supply_node = node
            else:
                building_nodes[node] = str(nd.get("name", node))

    if supply_node is None:
        raise ValueError("Kein Knoten mit is_supply_heating im Graphen.")
    j_supply, j_return = junctions[supply_node]
    pp.create_circ_pump_const_pressure(
        net, return_junction=j_return, flow_junction=j_supply,
        p_flow_bar=p_flow_bar, plift_bar=plift_bar, t_flow_k=t_supply_k,
        type="auto", name="energy_hub",
    )

    pipe_rows = []
    n_fallback = 0
    for u, v, ed in uesgraph.edges(data=True):
        d_in, _ = SystemModelHeating.find_pipe_parameter(ed["diameter"] * 1000)
        d_in *= d_factor
        length = ed["length"]
        k_mm = ed.get("roughness", default_k_mm) * k_factor
        # Σζ aus gezählten Formteilen bevorzugen (uesgraphs.fittings schreibt
        # ``sum_zetas`` je Strang auf die Kante). Nur wenn die Kante keine
        # kennt, greift zeta_fallback — und das wird unten gemeldet.
        if "sum_zetas" in ed:
            zeta = float(ed["sum_zetas"]) * zeta_factor
        else:
            zeta = _zeta_fallback_wert(zeta_fallback, length) * zeta_factor
            n_fallback += 1
        pair = {"u": u, "v": v, "length_m": length, "d_in_m": d_in}
        for idx, side in enumerate(("supply", "return")):
            pid = pp.create_pipe_from_parameters(
                net,
                from_junction=junctions[u][idx],
                to_junction=junctions[v][idx],
                length_km=length / 1000,
                inner_diameter_mm=d_in * 1000,
                k_mm=k_mm,
                loss_coefficient=zeta,
                sections=1,
                name=f"{side}_{ed.get('diameter')}_{ed.get('pipeID', '')}",
            )
            pair[f"pipe_{side}"] = pid
        pipe_rows.append(pair)

    if n_fallback:
        logger.warning(
            "%d von %d Kanten haben kein gezaehltes sum_zetas — zeta kommt "
            "dort aus zeta_fallback=%r. Wer die Formteile gezaehlt hat, "
            "sollte hier 0 sehen.",
            n_fallback, uesgraph.number_of_edges(), zeta_fallback,
        )

    consumers = {}
    for node, bname in building_nodes.items():
        js, jr = junctions[node]
        fc = pp.create_flow_control(
            net, from_junction=js, to_junction=jr,
            controlled_mdot_kg_per_s=MDOT_MIN_KG_S, name=bname,
        )
        consumers[bname] = {
            "node": node, "fc": fc,
            "supply_junction": js, "return_junction": jr,
        }

    return net, consumers, pd.DataFrame(pipe_rows)


def solve_step(
    net,
    consumers,
    mdot_by_station,
    p_flow_bar,
    plift_bar,
    pump_idx=0,
    friction_model="nikuradse",
    mdot_min_kg_s=MDOT_MIN_KG_S,
):
    """Solves the hydraulic net for exactly ONE step (single mdot vector, single
    supply pressure), for use inside an external step loop (e.g. an FMU
    co-simulation).

    This is the extracted loop body of :func:`run_hydraulics_timeseries`, plus
    a per-call update of the circulation pump's pressure — that update does
    not exist in the batch function, which only sets the pump once at
    :func:`build_hydraulic_net` time.

    Parameters
    ----------
    net, consumers
        Output of :func:`build_hydraulic_net` (or ``pp.from_json`` of the same).
    mdot_by_station : dict[str, float]
        Mass flow in kg/s per building name (keys of ``consumers``). Must
        cover EXACTLY the same station names as ``consumers`` — unlike
        :func:`run_hydraulics_timeseries`, this does not silently default
        missing/unknown stations, since a single mis-mapped step is exactly
        the kind of error a live coupling loop must catch immediately, not
        log and carry on.
    p_flow_bar, plift_bar : float
        Supply-side pressure and pump lift for this step (Pa/1e5 conversion
        is the caller's job — this function stays in pandapipes' native bar).
    pump_idx : int, default 0
        Row index into ``net.circ_pump_pressure`` — ``build_hydraulic_net``
        creates exactly one pump, so the default is correct unless the net
        was hand-modified.
    friction_model : str, default "nikuradse"
        Passed straight to ``pp.pipeflow``.
    mdot_min_kg_s : float
        Clamp floor, same rationale as :data:`MDOT_MIN_KG_S`.

    Returns
    -------
    dict with keys:
        ``"dp_building_bar"`` — {station_name: supply-minus-return pressure, bar}
        ``"pump"`` — {"mdot_kg_per_s": ..., "dp_bar": ...}

    Raises
    ------
    ValueError
        If ``mdot_by_station`` does not cover exactly ``consumers`` (station
        mapping mismatch — fail loud, do not guess which station is missing).
    pandapipes.pipeflow.PipeflowNotConverged
        Propagated as-is from ``pp.pipeflow`` if the hydraulic solve does not
        converge for this step — deliberately NOT caught here, a caller in a
        closed control loop must see this, not get a stale/NaN result.
    """
    given = set(mdot_by_station)
    expected = set(consumers)
    if given != expected:
        missing = sorted(expected - given)
        unknown = sorted(given - expected)
        raise ValueError(
            "mdot_by_station passt nicht zu consumers — "
            f"fehlend: {missing or 'keine'}, unbekannt: {unknown or 'keine'}. "
            "solve_step rät hier nicht (anders als run_hydraulics_timeseries), "
            "weil ein einzelner falsch zugeordneter Schritt in einer "
            "geschlossenen Regelschleife sofort auffallen muss."
        )

    for bname, info in consumers.items():
        val = float(mdot_by_station[bname])
        net.flow_control.at[info["fc"], "controlled_mdot_kg_per_s"] = max(
            val, mdot_min_kg_s
        )

    net.circ_pump_pressure.at[pump_idx, "p_flow_bar"] = p_flow_bar
    net.circ_pump_pressure.at[pump_idx, "plift_bar"] = plift_bar

    pp.pipeflow(net, mode="hydraulics", friction_model=friction_model,
                stop_condition="tol", iter=100, tol_p=1e-7, tol_v=1e-7)

    p_junction = net.res_junction["p_bar"]
    dp_building_bar = {
        bname: p_junction[info["supply_junction"]] - p_junction[info["return_junction"]]
        for bname, info in consumers.items()
    }
    pump = net.res_circ_pump_pressure.iloc[pump_idx]
    return {
        "dp_building_bar": dp_building_bar,
        "pump": {
            "mdot_kg_per_s": float(pump["mdot_from_kg_per_s"]),
            "dp_bar": float(pump["p_to_bar"] - pump["p_from_bar"]),
        },
    }


def run_hydraulics_timeseries(net, consumers, mdot_df, mdot_min_kg_s=MDOT_MIN_KG_S):
    """Solves the hydraulic net for every row of ``mdot_df``.

    Parameters
    ----------
    net, consumers
        Output of :func:`build_hydraulic_net`.
    mdot_df : pandas.DataFrame
        Index = timestamps, columns = building names (keys of ``consumers``),
        values = mass flow in kg/s. NaN or missing columns fall back to
        ``mdot_min_kg_s``.

    Returns
    -------
    dict of DataFrames (index = mdot_df.index):
        ``dp_building_bar`` — supply-minus-return pressure at each building,
        ``pipe_dp_bar`` — pressure drop per pipe (columns = pipe index),
        ``pump`` — mdot [kg/s] and dp [bar] of the circulation pump.
    """
    missing = sorted(set(consumers) - set(mdot_df.columns))
    if missing:
        logger.warning(
            "Kein Massenstrom für %d Gebäude — laufen mit %g kg/s: %s",
            len(missing), mdot_min_kg_s, ", ".join(missing),
        )
    unknown = sorted(set(mdot_df.columns) - set(consumers))
    if unknown:
        logger.warning("Spalten ohne Gebäude im Netz (ignoriert): %s",
                       ", ".join(unknown))

    dp_rows, pipe_rows, pump_rows = [], [], []
    for ts, row in mdot_df.iterrows():
        for bname, info in consumers.items():
            val = row.get(bname, np.nan)
            if not np.isfinite(val):
                val = 0.0
            net.flow_control.at[info["fc"], "controlled_mdot_kg_per_s"] = max(
                float(val), mdot_min_kg_s
            )
        pp.pipeflow(net, mode="hydraulics", stop_condition="tol", iter=100,
                    tol_p=1e-7, tol_v=1e-7)

        p_junction = net.res_junction["p_bar"]
        dp_rows.append({
            bname: p_junction[info["supply_junction"]]
            - p_junction[info["return_junction"]]
            for bname, info in consumers.items()
        })
        pipe_rows.append(
            (net.res_pipe["p_from_bar"] - net.res_pipe["p_to_bar"]).to_dict()
        )
        pump = net.res_circ_pump_pressure.iloc[0]
        pump_rows.append({
            "mdot_kg_per_s": pump["mdot_from_kg_per_s"],
            "dp_bar": pump["p_to_bar"] - pump["p_from_bar"],
        })

    return {
        "dp_building_bar": pd.DataFrame(dp_rows, index=mdot_df.index),
        "pipe_dp_bar": pd.DataFrame(pipe_rows, index=mdot_df.index),
        "pump": pd.DataFrame(pump_rows, index=mdot_df.index),
    }
