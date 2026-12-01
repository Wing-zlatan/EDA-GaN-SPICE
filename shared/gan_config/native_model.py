def builtin_model_text(parameters, *, model_name='gan_nested', geometry=None, instance_parameters=()):
    # 沿用Nano已有四端口内置模型声明，模型方程仍由厂商Nano提供。
    values = {name.lower(): value for name, value in parameters.items()}
    geometry = geometry or ' '.join(f'{name}={values[name]:.15g}' for name in ('w', 'l', 'nf'))
    lines = [f'.SUBCKT {model_name} d g s b {geometry}', '.MODEL core asm_gan', '+version = 101.0']
    lines.extend(f'+{name} = {value:.15g}' for name, value in values.items())
    extra = ''.join(f' {name.lower()}={name.lower()}' for name in instance_parameters)
    return '\n'.join([*lines, 'Mcore d g s b core w=w l=l nf=nf'+extra, f'.ENDS {model_name}', ''])
