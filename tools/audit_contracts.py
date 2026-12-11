#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare inspected native function contracts; --write records a reviewed source.

Updating digests does not establish compatibility. Review the source and run the
native integration tests before recording a new audited revision.
"""
import argparse
import ast
import pathlib
import textwrap
import subprocess
import sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from comfyui_spectrum_krea2.compat import source_digest
from comfyui_spectrum_krea2.contracts import CONTRACTS
from comfyui_spectrum_krea2.variants import GATED_PROJECTIONS, PREFETCH, PROJECTIONS, RELEASES

REQUESTS={
    'comfy/ldm/krea2/model.py':{
        'SingleStreamDiT':['_forward','forward','process_img','_unpack_context'],
        **{name:['forward'] for name in ['LastLayer','RMSNorm','QKNorm','SwiGLU','Attention','SimpleModulation','DoubleSharedModulation','TextFusionBlock','TextFusionTransformer','SingleStreamBlock']}},
    'comfy/k_diffusion/sampling.py':{None:['sample_euler','sample_dpmpp_2m',
                                           'sample_res_multistep','res_multistep',
                                           'sample_gradient_estimation',
                                           'sample_deis','sample_ipndm','sample_ipndm_v',
                                           'sample_er_sde','sample_sa_solver','sample_sa_solver_pece',
                                           'sigma_to_half_log_snr',
                                           'offset_first_sigma_for_snr']},
    'comfy/k_diffusion/sa_solver.py':{None:[
        'compute_stochastic_adams_b_coeffs',
        'compute_simple_stochastic_adams_b_coeffs',
        'compute_exponential_coeffs', 'get_tau_interval_func']},
    'comfy/k_diffusion/deis.py':{None:['get_deis_coeff_list','edm2t','cal_poly',
                                       'cal_intergrand','t2alpha_fn']},
    'comfy/samplers.py':{'KSAMPLER':['sample']},
    'comfy/ldm/flux/layers.py':{None:['timestep_embedding']},
}


def collect(root):
    contracts={}
    for path,groups in REQUESTS.items():
        source=(root/path).read_text()
        tree=ast.parse(source)
        for cls,names in groups.items():
            body=tree.body if cls is None else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body
            for name in names:
                node=next(n for n in body if isinstance(n,ast.FunctionDef) and n.name==name)
                lines=source.splitlines(keepends=True)
                first=min([node.lineno]+[n.lineno for n in node.decorator_list])-1
                code=''.join(lines[first:node.end_lineno])
                prefix=('deis' if path.endswith('/deis.py') else
                        'sa_solver' if path.endswith('/sa_solver.py') else
                        {'SingleStreamDiT':'model','LastLayer':'last',
                         'KSAMPLER':'sampler'}.get(cls, cls or 'native'))
                value=source_digest(code)
                contracts[prefix+'.'+name]=value
                if cls in {'SingleStreamDiT','LastLayer'} and name=='forward':
                    contracts[cls+'.forward']=value
    return contracts


def projection_helpers(root, gated=False):
    helpers = {}
    model_helpers = ("_project_group", "_range")
    linear_helpers = ("shared_int8_input",)
    if gated:
        model_helpers += ("_prepare_gate", "_gate_result", "_report_gate", "_forward_native")
        linear_helpers += ("gated_int8_input", "_resident_int8_modules")
    for filename, names in (("ldm/krea2/model.py", model_helpers), ("ops.py", linear_helpers)):
        source = (root / "comfy" / filename).read_text()
        lines = source.splitlines(keepends=True)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef) and node.name in names:
                first = min([node.lineno] + [n.lineno for n in node.decorator_list]) - 1
                code = textwrap.dedent("".join(lines[first:node.end_lineno]))
                prefix = "linear." if filename == "ops.py" else "native."
                if node.name == "_forward_native":
                    prefix = "model."
                key = prefix + node.name
                if key in helpers:
                    raise SystemExit(f"Ambiguous projection helper {key}")
                helpers[key] = source_digest(code)
    return helpers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comfy-root',type=pathlib.Path,required=True)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    found=collect(args.comfy_root)
    if args.write:
        revision=subprocess.check_output(['git','-C',str(args.comfy_root),'rev-parse','HEAD'],text=True).strip()
        path=pathlib.Path(__file__).resolve().parents[1]/'comfyui_spectrum_krea2/contracts.py'
        import pprint
        path.write_text('# SPDX-License-Identifier: GPL-3.0-or-later\n# Canonical AST SHA-256 contracts: ComfyUI '+revision+'\nCONTRACTS = '+pprint.pformat(found,sort_dicts=True)+'\n')
    else:
        expected = dict(CONTRACTS)
        if found.get("model.forward") == PREFETCH["model.forward"]:
            expected.update(PREFETCH)
        expected.update({k:v for k,v in RELEASES.items() if found.get(k) == v})
        if found.get("Attention.forward") == GATED_PROJECTIONS["Attention.forward"]:
            found.update(projection_helpers(args.comfy_root, gated=True))
            expected.update(GATED_PROJECTIONS)
        elif found.get("Attention.forward") == PROJECTIONS["Attention.forward"]:
            found.update(projection_helpers(args.comfy_root))
            expected.update(PROJECTIONS)
        changed=sorted(k for k in set(found)|set(expected) if found.get(k)!=expected.get(k))
        if changed:
            details = '; '.join(f"{key}: expected {expected.get(key)!r}, audited {found.get(key)!r}" for key in changed)
            raise SystemExit('Native source contracts differ: ' + details)
        print(f'{len(found)} native source contracts match')


if __name__=='__main__':
    main()
