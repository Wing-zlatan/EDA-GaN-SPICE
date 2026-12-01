from gan_config.native_ac import capacitance_reader, render_capacitance_netlist as _render


def render_capacitance_netlist(sweep, *, w_um, l_um, nf=1.0, field_plate_geometry=None):
    from gan_config.geometry import nf_assignment
    text = _render(sweep, w_um=w_um, l_um=l_um)
    suffix = nf_assignment(nf)
    if field_plate_geometry:
        from gan_hemt_agent.extraction.fieldplates import geometry_values
        suffix += ''.join(f' {n.lower()}={v:.15g}' for n, v in geometry_values(field_plate_geometry).items())
    if not suffix:
        return text
    return "\n".join(line + suffix if line.startswith("x") else line
                     for line in text.splitlines()) + "\n"

__all__ = ["capacitance_reader", "render_capacitance_netlist"]
