"""Convert tidy DC CSV records into MeQLab's native `.pms` sweep format.

Format reference (official demo data shipped with MS-MeQLab,
`document/quickstart/MeQLab_bin_model_quickstart/1_demo_data/nmos/iv/...`):

    // Platform Design Automation
    // Sweep Data
    {group=Id_Vg,y=(Id),x=Vgs,p=Vbs(0.000,-0.6250,...),condition=(ref_vs=0.00000,vds=0.0500000),device=(type=Mosfet,polarity=NMOS,w=0.3,t=-40.0,l=0.25)}
    -0.200000\t5.05523e-16\t...

One `{...}` header per page/group; data rows are tab separated with the x value
first and one column per `p` branch.  Temperature is written in Celsius (`t=`),
width/length in microns (`w=`/`l=`).

DC scope: `dc_transfer` sweeps Vgs at fixed Vds (branch param = Vds), and
`dc_output` sweeps Vds at fixed Vgs (branch param = Vgs).  Sweeps that share a
temperature become one file with one branch per bias; files are kept per
temperature so `t=` stays well defined.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

KELVIN_OFFSET = 273.15


@dataclass
class PmsSweep:
    """One `.pms` file we handed to MeQLab (also the key to read sims back)."""

    data_source_name: str
    kind: str  # dc_transfer | dc_output
    temperature_k: float
    branches: list[float]  # branch bias values (Vds for transfer, Vgs for output)
    x_values: list[float]  # shared sweep grid (Vgs for transfer, Vds for output)
    y_values: list[list[float]]  # [x_index][branch_index]
    # The agent-side dataset id (manifest dataset id, e.g. "dc_transfer");
    # simulated records must carry the same id as measured records so the
    # optimizer's alignment accepts them.
    agent_dataset_id: str = ""

    def dataset_id(self, branch: float) -> str:
        if self.kind == "dc_transfer":
            return f"T{self.temperature_k:g}_VDS{branch:g}"
        return f"T{self.temperature_k:g}_VGS{branch:g}"

    def dataset_ids(self) -> list[str]:
        return [self.dataset_id(branch) for branch in self.branches]


def render_pms(sweep: PmsSweep, *, w_um: float, l_um: float, polarity: str = "NMOS", nf: float = 1.0, field_plate_geometry=None) -> str:
    from gan_config.geometry import nf_assignment
    nf_text = nf_assignment(nf, separator=",")
    if field_plate_geometry:
        from gan_hemt_agent.extraction.fieldplates import geometry_values
        nf_text += ''.join(f',{n.lower()}={v:.15g}' for n, v in geometry_values(field_plate_geometry).items())
    header = _header(sweep, w_um=w_um, l_um=l_um, polarity=polarity)
    if nf_text:
        header = header[:-2] + nf_text + ")}"  # nf is an instance device field.
    lines = ["// Platform Design Automation", "// Sweep Data", header]
    for x, row in zip(sweep.x_values, sweep.y_values):
        cells = [f"{x:.10g}", *(f"{value:.10g}" for value in row)]
        lines.append("\t".join(cells))
    return "\n".join(lines) + "\n"


def _header(sweep: PmsSweep, *, w_um: float, l_um: float, polarity: str) -> str:
    branches = ",".join(f"{value:.15g}" for value in sweep.branches)
    group = "Id_Vg" if sweep.kind == "dc_transfer" else "Id_Vd"
    x = "Vgs" if sweep.kind == "dc_transfer" else "Vds"
    p = "Vds" if sweep.kind == "dc_transfer" else "Vgs"
    t_c = sweep.temperature_k - KELVIN_OFFSET
    return (
        f"{{group={group},y=(Id),x={x},p={p}({branches}),"
        f"condition=(ref_vs=0.00000),"
        f"device=(type=Mosfet,polarity={polarity},w={w_um:.15g},t={t_c:.15g},l={l_um:.15g})}}"
    )


def dc_records_to_sweeps(
    rows: list[dict[str, float]],
    kind: str,
    *,
    data_source_prefix: str,
    agent_dataset_id: str = "",
) -> list[PmsSweep]:
    """Group tidy records `(vgs,vds,temperature,id,sweep_id)` into PmsSweep files."""

    if kind not in {"dc_transfer", "dc_output"}:
        raise ValueError(f"unsupported DC kind for PMS conversion: {kind}")
    groups: dict[float, dict[float, dict[float, float]]] = {}
    for row in rows:
        temperature = float(row.get("temperature", 300.0))
        x = float(row["vgs"] if kind == "dc_transfer" else row["vds"])
        branch = float(row["vds"] if kind == "dc_transfer" else row["vgs"])
        current = float(row["id"])
        groups.setdefault(temperature, {}).setdefault(branch, {})[x] = current

    sweeps: list[PmsSweep] = []
    for temperature in sorted(groups):
        by_branch = groups[temperature]
        branches = sorted(by_branch)
        grids = [sorted(by_branch[branch]) for branch in branches]
        reference = grids[0]
        if any(grid != reference for grid in grids[1:]):
            raise ValueError(
                f"DC sweeps at T={temperature} have mismatched x grids; "
                "per-branch re-sampling is not supported yet"
            )
        y_values = [[by_branch[branch][x] for branch in branches] for x in reference]
        tag = f"{temperature:g}".replace("-", "m").replace(".", "p")
        sweeps.append(
            PmsSweep(
                data_source_name=f"{data_source_prefix}_T{tag}",
                kind=kind,
                temperature_k=temperature,
                branches=branches,
                x_values=reference,
                y_values=y_values,
                agent_dataset_id=agent_dataset_id,
            )
        )
    if not sweeps:
        raise ValueError(f"no DC records to convert for {kind}")
    return sweeps


def parse_numeric_blocks(payload: bytes | str) -> list[list[list[float]]]:
    """Parse `.pms`-like text into blocks of numeric rows.

    Returns one block per `{...}` header (or per blank-line separated chunk):
    each block is a list of `[x, y1, y2, ...]` float rows.  Headers and comment
    lines are skipped, so the parser tolerates simulated-data files whose exact
    header grammar differs from measured `.pms`.
    """

    if isinstance(payload, bytes):
        payload = payload.decode("utf-8", errors="replace")
    blocks: list[list[list[float]]] = []
    current: list[list[float]] = []
    for raw in payload.splitlines():
        line = raw.strip()
        # A new block starts at each `{...}` header; blank lines and comments
        # are ignored so simulated-data files without headers still parse.
        if line.startswith("{"):
            if current:
                blocks.append(current)
                current = []
            continue
        if not line or line.startswith(("//", "*")):
            continue
        cells = [item for item in line.replace(",", " ").split() if item]
        numbers: list[float] = []
        for cell in cells:
            try:
                numbers.append(float(cell))
            except ValueError:
                numbers = []
                break
        if numbers:
            current.append(numbers)
    if current:
        blocks.append(current)
    return blocks


def sweep_records(
    sweep: PmsSweep,
    blocks: list[list[list[float]]],
    *,
    current_scale: float = 1.0,
) -> list[dict[str, float]]:
    """Map parsed sim-data blocks back into records for one layout.

    MeQLab writes simulated pages positionally on the measured grid but rounds
    printed x values to ~6 significant digits; the record coordinates are
    therefore restored from the layout grid after checking printed coordinates,
    row count, column count and finiteness. Incomplete or wrong grids fail.
    """

    records: list[dict[str, float]] = []
    if len(blocks) != 1 or len(blocks[0]) != len(sweep.x_values):
        raise ValueError("MeQLab DC result contains duplicate pages or an incomplete grid")
    for block in blocks:
        for row_index, row in enumerate(block):
            if len(row) != len(sweep.branches) + 1:
                raise ValueError("MeQLab DC result has missing or extra branch columns")
            if not all(math.isfinite(value) for value in row):
                raise ValueError("MeQLab DC result has non-finite values")
            x = sweep.x_values[row_index]
            if not math.isclose(row[0], x, rel_tol=5e-6, abs_tol=1e-9):
                raise ValueError("MeQLab DC result has an unexpected sweep coordinate")
            values = row[1:]
            for branch_index, branch in enumerate(sweep.branches):
                if sweep.kind == "dc_transfer":
                    vgs, vds = x, branch
                else:
                    vgs, vds = branch, x
                records.append(
                    {
                        "dataset_id": sweep.agent_dataset_id or sweep.dataset_id(branch),
                        "vgs": vgs,
                        "vds": vds,
                        "temperature": sweep.temperature_k,
                        "id": values[branch_index] * current_scale,
                    }
                )
    return records
