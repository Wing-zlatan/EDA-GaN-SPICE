"""Full PULSE waveforms dispatched separately from legacy recovery transients."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math

from gan_hemt_agent.datasets import load_dataset_records
from gan_hemt_agent.mcp_client.analysis_data import AnalysisSweep
from gan_hemt_agent.mcp_client import native_transient as recovery
from gan_hemt_agent.pulse_pms import PROTOCOL, validate_protocol, voltage_at

pulse_current_divisor = recovery.pulse_current_divisor


@dataclass
class WaveformSweep(AnalysisSweep):
    waveform_protocol: dict = field(default_factory=dict)


def pulse_sweeps(spec):
    if spec.protocol.get("protocol") != PROTOCOL:
        if spec.format == "pulse_pms":
            raise ValueError("Pulse PMS simulation requires the complete waveform protocol")
        return recovery.pulse_sweeps(spec)
    protocol = validate_protocol(spec.protocol)
    required_units = {"time": "s", "id": "A", "vgs": "V", "vds": "V", "temperature": "K"}
    if any(spec.units.get(k, v) != v for k, v in required_units.items()):
        raise ValueError("Full Pulse waveforms require explicit SI/canonical units")
    grouped = {}
    for row in load_dataset_records(spec):
        identity = (
            row.get("pulse_id", spec.id),
            float(row["temperature"]),
            float(row["w_um"]),
            float(row["l_um"]),
            float(row.get("nf", 1)),
        )
        grouped.setdefault(identity, []).append(row)
    if not grouped:
        raise ValueError("Empty Pulse waveform")
    sweeps = []
    for identity, points in grouped.items():
        points.sort(key=lambda p: p["time"])
        count = round((protocol["tstop_s"] - protocol["tstart_s"]) / protocol["tstep_s"]) + 1
        if len(points) != count:
            raise ValueError("Incomplete Pulse waveform grid")
        for i, row in enumerate(points):
            if not all(
                math.isfinite(float(row[k])) for k in ("time", "id", "vgs", "vds", "temperature")
            ):
                raise ValueError("Nonfinite Pulse waveform")
            if not math.isclose(
                row["time"],
                protocol["tstart_s"] + i * protocol["tstep_s"],
                rel_tol=1e-10,
                abs_tol=1e-15,
            ):
                raise ValueError("Wrong Pulse waveform time grid")
            for axis, name in (("gate", "vgs"), ("drain", "vds")):
                if not math.isclose(
                    row[name], voltage_at(row["time"], protocol[axis]), rel_tol=1e-7, abs_tol=1e-8
                ):
                    raise ValueError("Observed voltages disagree with Pulse waveform protocol")
        token = hashlib.sha256(
            json.dumps([spec.id, identity, protocol], sort_keys=True).encode()
        ).hexdigest()[:16]
        sweeps.append(
            WaveformSweep(
                "pulse_wave_" + token,
                "pulse",
                points,
                ["id"],
                ["Pulse"],
                identity[1],
                None,
                {
                    "vgs": protocol["gate"]["pulse_v"],
                    "vds": protocol["drain"]["pulse_v"],
                    "tstart": protocol["tstart_s"],
                    "tstep": protocol["tstep_s"],
                    "tstop": protocol["tstop_s"],
                },
                {"time": 1.0, "id": 1.0},
                current_per_mm=False,
                waveform_protocol=protocol,
            )
        )
    return sweeps


def pulse_windows(sweep):
    return [sweep] if isinstance(sweep, WaveformSweep) else recovery.pulse_windows(sweep)


def render_pulse_pms(sweep, **kwargs):
    if not isinstance(sweep, WaveformSweep):
        return recovery.render_pulse_pms(sweep, **kwargs)
    # Keep the simulator page's fitted output Id. The original full PMS and
    # canonical records retain Vg/Vd, checked point by point by the native reader.
    return recovery.render_pulse_pms(sweep, **kwargs)


def _instance(w_um, l_um, nf, geometry):
    from gan_config.geometry import nf_assignment
    from gan_hemt_agent.extraction.fieldplates import geometry_values

    return (
        f"w={w_um * 1e-6:.15g} l={l_um * 1e-6:.15g}"
        + nf_assignment(nf)
        + "".join(f" {n.lower()}={v:.15g}" for n, v in geometry_values(geometry or {}).items())
    )


def render_transient(
    sweep,
    *,
    model_path,
    w_um,
    l_um,
    model_name="asmhemt1010",
    solver_profile="legacy_strict_v1",
    nf=1.0,
    field_plate_geometry=None,
):
    if not isinstance(sweep, WaveformSweep):
        return recovery.render_transient(
            sweep,
            model_path=model_path,
            w_um=w_um,
            l_um=l_um,
            model_name=model_name,
            solver_profile=solver_profile,
            nf=nf,
            field_plate_geometry=field_plate_geometry,
        )
    from gan_config.native_recovery import PULSE_SOLVER_OPTIONS

    p = validate_protocol(sweep.waveform_protocol)
    lines = [
        "ASM-HEMT absolute-time Pulse waveform",
        f'.inc "{model_path}"',
        f".temp {sweep.temperature_k - 273.15:.15g}",
        ".options pei_gen_output=1 spice_output=1 numdgt=12 measdgt=12 ingold=2",
        ".option " + PULSE_SOLVER_OPTIONS[solver_profile],
        f"x1 d g 0 0 {model_name} " + _instance(w_um, l_um, nf, field_plate_geometry),
    ]
    for axis, source, node in (("gate", "vg", "g"), ("drain", "vd", "d")):
        v = p[axis]
        numbers = [
            v[k]
            for k in ("initial_v", "pulse_v", "delay_s", "rise_s", "fall_s", "width_s", "period_s")
        ]
        lines.append(f"{source} {node} 0 PULSE(" + " ".join(f"{x:.15g}" for x in numbers) + ")")
    lines += [
        "Hid idout 0 vd -1",
        f".tran {p['tstep_s']:.15g} {p['tstop_s']:.15g} {p['tstart_s']:.15g}",
        ".print tran v(idout) v(g) v(d)",
        ".end",
    ]
    return "\n".join(lines) + "\n"


def waveform_reader(sweep, marker, divisor):
    """Reader for the native Idout, Vg, Vd print order, with absolute time."""
    gates = ",".join(f"{float(p['vgs']):.17g}" for p in sweep.points)
    drains = ",".join(f"{float(p['vds']):.17g}" for p in sweep.points)
    return f"""import java.util.*;
import java.io.*;
try {{
rows=new ArrayList();
file=new java.io.File(pathHolder.getNetlistPath());
raw=file.getParent()+"/output.output/"+com.platformda.utility.common.FileUtil.getBaseName(file)+".printtr0";
br=new BufferedReader(new FileReader(raw));
while((line=br.readLine())!=null) {{
 fields=line.trim().split("\\\\s+");
 if(fields.length==4) {{
  try {{ row=new double[4];
   for(int k=0;k<4;k++) {{ row[k]=Double.parseDouble(fields[k].replace('D','e'));
    if(Double.isNaN(row[k]) || Double.isInfinite(row[k])) throw new Exception("Invalid Pulse current"); }}
   rows.add(row);
  }} catch(NumberFormatException ex) {{ }}
 }}
}}
br.close();
if(rows.size()<2) throw new Exception("Incomplete native transient output");
for(int i=1;i<rows.size();i++) if(rows.get(i)[0]<=rows.get(i-1)[0]) throw new Exception("Wrong Pulse time ordering");
expectedGate=new double[]{{{gates}}}; expectedDrain=new double[]{{{drains}}};
x=page.getXValues(); y=page.getYValues(0,0); cursor=0;
if(x.length!=expectedGate.length) throw new Exception("Wrong Pulse grid");
for(int i=0;i<x.length;i++) {{
 target=x[i];
 while(cursor+1<rows.size() && rows.get(cursor+1)[0]<target) cursor++;
 if(cursor+1>=rows.size() || rows.get(cursor)[0]>target) throw new Exception("Pulse time outside output");
 left=rows.get(cursor); right=rows.get(cursor+1);
 ratio=(target-left[0])/(right[0]-left[0]);
 gate=left[2]+ratio*(right[2]-left[2]); drain=left[3]+ratio*(right[3]-left[3]);
 if(Math.abs(gate-expectedGate[i])>1e-7*Math.max(1,Math.abs(expectedGate[i])) || Math.abs(drain-expectedDrain[i])>1e-7*Math.max(1,Math.abs(expectedDrain[i]))) throw new Exception("Wrong Pulse bias");
 y[i]=(left[1]+ratio*(right[1]-left[1]))/{divisor:.17g};
 if(Double.isNaN(y[i]) || Double.isInfinite(y[i])) throw new Exception("Invalid Pulse current");
}}
com.platformda.utility.common.FileUtil.saveFile("OK", {json.dumps(marker)});
}} catch(Exception error) {{
 reason=error.getMessage(); numerical=reason!=null && (reason.startsWith("Wrong Pulse") || reason.equals("Invalid Pulse current") || reason.equals("Pulse time outside output") || reason.equals("Incomplete native transient output"));
 com.platformda.utility.common.FileUtil.saveFile((numerical ? "INVALID:" : "ERROR:")+error.toString(), {json.dumps(marker)});
}}
"""
