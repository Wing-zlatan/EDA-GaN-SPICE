"""Custom Nano AC pages for terminal capacitances at the measured frequency."""

from __future__ import annotations

from typing import Protocol


class AnalysisSweep(Protocol):
    frequency_hz: float
    temperature_k: float
    x_values: list[float]
    points: list[dict]
    conditions: dict[str, float]


def render_capacitance_netlist(sweep: AnalysisSweep, *, w_um: float, l_um: float) -> str:
    frequency = float(sweep.frequency_hz)
    lines = [
        "ASM-HEMT MeQLab terminal AC capacitance",
        '.inc "__MODEL_PATH__"',
        ".options pei_gen_output=1 spice_output=1 numdgt=12 measdgt=12 ingold=2",
        f".temp {sweep.temperature_k - 273.15:.15g}",
    ]
    outputs = []
    # Separate biased copies preserve a complete measured Vgs curve while
    # obtaining both columns of Y in one native AC evaluation.
    for index, vgs in enumerate(sweep.x_values):
        for port in (1, 2):
            suffix = f"{index}_{port}"
            lines.extend(
                [
                    f"vg{suffix} g{suffix} 0 DC {vgs:.15g} AC {int(port == 1)}",
                    f"vd{suffix} d{suffix} 0 DC {sweep.conditions['vds']:.15g} AC {int(port == 2)}",
                    (
                        f"x{suffix} d{suffix} g{suffix} 0 0 __MODEL_NAME__ "
                        f"w={w_um * 1e-6:.15g} l={l_um * 1e-6:.15g}"
                    ),
                ]
            )
            outputs.extend([f"ii(vg{suffix})", f"ii(vd{suffix})"])
    lines.extend(
        [
            f".ac lin 1 {frequency:.15g} {frequency:.15g}",
            ".print ac " + " ".join(outputs),
            ".end",
        ]
    )
    return "\n".join(lines) + "\n"


def capacitance_reader(sweep: AnalysisSweep | None, marker: str) -> str:
    # 共享页面类型可用于多个尺寸温度，Wing读取当前页；Nano保留冻结扫描值。
    points = str(len(sweep.points)) if sweep is not None else "page.getXValues().length"
    columns = str(1 + 4 * len(sweep.points)) if sweep is not None else "(1+4*page.getXValues().length)"
    frequency = f"{float(sweep.frequency_hz):.17g}" if sweep is not None else 'page.getPageType().getCondition("freq")'
    tolerance = f"{float(sweep.frequency_hz) * 1e-8:.17g}" if sweep is not None else f"({frequency}*1e-8)"
    return f"""import java.io.*;
file=new java.io.File(pathHolder.getNetlistPath());
raw=file.getParent()+"/output.output/"+com.platformda.utility.common.FileUtil.getBaseName(file)+".printac0";
br=new BufferedReader(new FileReader(raw));
result=null; count=0;
while((line=br.readLine())!=null) {{
  fields=line.trim().split("\\\\s+");
  if(fields.length=={columns}) {{
    try {{
      row=new double[{columns}];
      for(int k=0;k<{columns};k++) row[k]=Double.parseDouble(fields[k]);
      result=row; count++;
    }} catch(NumberFormatException ex) {{ }}
  }}
}}
br.close();
if(count!=1 || Math.abs(result[0]-{frequency})>{tolerance}) throw new Exception("Wrong native AC frequency/output");
omega=2*Math.PI*result[0];
label=page.getPageType().getYName().toLowerCase();
// Imaginary Y entries are minus voltage-source branch currents.
if(page.getXValues().length!={points}) throw new Exception("Wrong native C-V bias grid");
for(int i=0;i<page.getXValues().length;i++) {{
  k=1+4*i;
  if(label.equals("cgs")) cap=-(result[k]+result[k+2])/omega;
  else if(label.equals("cgd")) cap=result[k+2]/omega;
  else if(label.equals("cds")) cap=-(result[k+3]+result[k+2])/omega;
  else throw new Exception("Unexpected native C-V observable");
  if(Double.isNaN(cap) || Double.isInfinite(cap)) throw new Exception("Invalid native capacitance");
  page.getYValues(0,0)[i]=cap;
}}
com.platformda.utility.common.FileUtil.saveFile("OK", "{marker}");
"""
