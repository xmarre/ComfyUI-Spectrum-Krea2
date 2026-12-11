import contextlib
from functools import partial
import copy
import dataclasses
import types
import uuid
import pytest
import torch
from native_components import tiny_model
from comfyui_spectrum_krea2.adapter import diffusion, project, CAPTURE
from comfyui_spectrum_krea2.compat import model_contract, verified
from comfyui_spectrum_krea2.config import Config
from comfyui_spectrum_krea2.forecast import ForecastUnavailable
from comfyui_spectrum_krea2.runtime import CURRENT, REPORTS, Session
from comfyui_spectrum_krea2.sampling import Binding


def inputs(model, batch=1, shape=(5,7), temporal=False):
    x=torch.randn(batch,model.channels,*shape,dtype=model.dtype)
    if temporal:
        x=x.unsqueeze(2)
    return x,torch.full((batch,),.7),torch.randn(batch,3,model.txtlayers*model.txtdim,dtype=model.dtype)


def setup_session(model,x,config=None):
    binding=Binding(config or Config())
    session=Session(binding,binding.config,[-1.,-.6,-.2,.2,.6],model,'weights',x.shape[0],tuple(x.shape[-2:]))
    session.weight_owner=types.SimpleNamespace(current_weight_patches_uuid='weights')
    session.active_step=0
    return binding,session


def call(model,binding,x,t,context,refs=None,options=None,**kw):
    from comfy.patcher_extension import WrapperExecutor
    options=options or {'uuids':[uuid.UUID(int=1)],'cond_or_uncond':[0]}
    executor=WrapperExecutor.new_class_executor(model._forward,model,[partial(diffusion,binding)])
    return executor.execute(x,t,context,ref_latents=refs,transformer_options=options,**kw)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('shape',[(4,6),(5,7),(6,4)])
@pytest.mark.parametrize('temporal',[False,True])
@pytest.mark.parametrize('ref_method',[None,'index','index_timestep_zero'])
def test_actual_native_parity_and_exact_image_projection(native,dtype,shape,temporal,ref_method):
    model=tiny_model(native[0],dtype)
    assert model_contract(model)
    x,t,context=inputs(model,shape=shape,temporal=temporal)
    refs=None if ref_method is None else [torch.randn(1,2,4,6,dtype=dtype)]
    binding,session=setup_session(model,x)
    with torch.no_grad():
        expected=model(x,t,context,ref_latents=refs,ref_latents_method=ref_method)
        rng=torch.random.get_rng_state().clone()
        token=CURRENT.set(session)
        try:
            actual=call(model,binding,x,t,context,refs,ref_latents_method=ref_method)
        finally:
            CURRENT.reset(token)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        assert torch.equal(rng,torch.random.get_rng_state())
        stream=next(iter(session.streams.values()))
        feature=stream.history.features[-1]
        assert feature.shape==(1,((shape[0]+1)//2)*((shape[1]+1)//2),32)
        projected=project(model,feature,t,x)
        torch.testing.assert_close(projected,expected,atol=1e-6 if dtype==torch.float32 else .001,rtol=1e-4 if dtype==torch.float32 else .01)
    assert len(model.last._forward_pre_hooks)==0
    assert CAPTURE.get() is None


class Owner:
    def __init__(self,model,binding,options,context,split=False):
        self.binding=binding
        self.options=options
        self.context=context
        self.split=split
        self.model_patcher=types.SimpleNamespace(
            model=types.SimpleNamespace(),
            get_model_object=lambda name: types.SimpleNamespace(noise_scale=1.0),
        )
        self.inner_model=types.SimpleNamespace(diffusion_model=model,current_weight_patches_uuid='weights',
             model_sampling=types.SimpleNamespace(noise_scaling=lambda sigma,noise,latent,max_denoise: noise,
                                                 inverse_noise_scaling=lambda sigma,x:x))
        self.conds={'positive':[],'negative':[]}
        self.cfg=3.5 if split else 1.

    def __call__(self,x,t,model_options,seed):
        from comfy.patcher_extension import WrapperExecutor
        executor=WrapperExecutor.new_class_executor(self.predict,self,[self.binding.predict])
        return executor.execute(x,t,model_options,seed)

    def predict(self,x,t,model_options,seed):
        branches=(0,1) if self.split else (0,)
        out=[]
        for branch in branches:
            opts={**self.options,'uuids':[uuid.UUID(int=branch+1)],'cond_or_uncond':[branch]}
            out.append(call(self.inner_model.diffusion_model,self.binding,x,t,self.context+branch,options=opts))
        return out[0] if not self.split else out[1]+self.cfg*(out[0]-out[1])


def run(model, config=None, steps=12, split=False, sigmas=None, options=None, callback=None,sampler_name='sample_euler',sampler_options=None,wrapped=True,conds=None,stage=None):
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling
    from comfy.patcher_extension import WrapperExecutor
    binding=Binding(config or Config())
    x,t,context=inputs(model)
    options=options or {}
    owner=Owner(model,binding,options,context,split)
    if conds is not None:
        owner.conds=conds
    sampler=KSAMPLER(getattr(sampling,sampler_name),extra_options=sampler_options or {})
    sigmas=torch.linspace(1.,0.,steps+1) if sigmas is None else sigmas
    # Unwrapped: plain native KSAMPLER; the model wrappers pass through with
    # no active Spectrum session.
    executor=WrapperExecutor.new_class_executor(sampler.sample,sampler,[binding.sampler] if wrapped else [])
    reports=[]
    token=REPORTS.set(reports)
    model_options = {"transformer_options": options}
    if stage is not None:
        model_options["spectrum_krea2_stage"] = stage
    try:
        with torch.no_grad():
            result=executor.execute(owner,sigmas,{"model_options": model_options},callback,x,torch.zeros_like(x))
    finally:
        REPORTS.reset(token)
    return result,(reports[0] if reports else None)


def test_unnamed_solver_callable_falls_back_to_native(native):
    # functools.partial has no __name__; it must reach native fallback, not crash.
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling
    from comfy.patcher_extension import WrapperExecutor
    model=tiny_model(native[0])
    x,t,context=inputs(model)
    binding=Binding(Config())
    owner=Owner(model,binding,{},context,False)
    sigmas=torch.linspace(1.,0.,9)
    reports=[]
    token=REPORTS.set(reports)
    try:
        with torch.no_grad():
            sampler=KSAMPLER(partial(sampling.sample_euler,s_churn=0.))
            executor=WrapperExecutor.new_class_executor(sampler.sample,sampler,[binding.sampler])
            result=executor.execute(owner,sigmas,{'model_options':{'transformer_options':{}}},None,x,torch.zeros_like(x))
            native=KSAMPLER(sampling.sample_euler).sample(owner,sigmas,{'model_options':{'transformer_options':{}}},None,x,torch.zeros_like(x))
    finally:
        REPORTS.reset(token)
    assert reports[0]['fallback'].startswith('only audited native')
    assert reports[0]['forecast']==0
    torch.testing.assert_close(result,native,atol=0,rtol=0)
    assert CURRENT.get() is None


@pytest.mark.parametrize('sampler_name',[
    'sample_euler', 'sample_dpmpp_2m',
    'sample_res_multistep', 'sample_gradient_estimation',
    'sample_deis', 'sample_ipndm', 'sample_ipndm_v', 'sample_er_sde',
])
@pytest.mark.parametrize('split',[False,True])
def test_real_sampler_forecasts_and_fresh_runs(native,sampler_name,split):
    model=tiny_model(native[0])
    _,report=run(model,split=split,sampler_name=sampler_name)
    assert report['outer_steps']==12
    assert report['forecast']>0 and report['actual']>=6
    assert report['actual']+report['forecast']==12*(2 if split else 1)
    assert report['fallback'] is None
    _,second=run(model,split=split,sampler_name=sampler_name)
    assert second['actual']==report['actual'] and second['forecast']==report['forecast']
    assert not model.last._forward_pre_hooks and CURRENT.get() is None


@pytest.mark.parametrize('reason,options',[('external',{'patches':{'post_input':[]}}),('external',{'wrappers':{'diffusion_model':{'other':[lambda *a:None]}}})])
def test_unsupported_options_are_bitwise_native(native,reason,options):
    model=tiny_model(native[0])
    torch.manual_seed(123)
    expected,baseline=run(model,Config(window=0),options=options)
    torch.manual_seed(123)
    actual,report=run(model,options=options)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert report['forecast']==0 and reason in report['fallback']


@pytest.mark.parametrize('sigmas',[torch.tensor([1.,.8,.8,.4,0.]),torch.tensor([1.,.5,.6,0.])])
def test_duplicate_and_nonmonotonic_sigmas_preserve_native(native,sigmas):
    model=tiny_model(native[0])
    torch.manual_seed(99)
    baseline,_=run(model,Config(window=0),sigmas=sigmas)
    torch.manual_seed(99)
    actual,report=run(model,sigmas=sigmas)
    torch.testing.assert_close(actual,baseline,atol=0,rtol=0,equal_nan=True)
    assert report['forecast']==0 and 'strictly decreasing' in report['fallback']


def test_exception_cleans_context_and_hook_and_allows_reuse(native):
    model=tiny_model(native[0])
    def fail(*args):
        raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError,match='cancelled'):
        run(model,callback=fail)
    assert CURRENT.get() is None and CAPTURE.get() is None
    assert not model.last._forward_pre_hooks
    _,report=run(model)
    assert report['forecast']>0


def test_native_error_propagates_and_hook_cleanup(native,monkeypatch):
    model=tiny_model(native[0])
    x,t,c=inputs(model)
    b,s=setup_session(model,x)
    def fail(*args,**kw):
        raise ValueError('native failure')
    monkeypatch.setattr(model.blocks[0],'forward',fail)
    token=CURRENT.set(s)
    try:
        with torch.no_grad(),pytest.raises(ValueError,match='native failure'):
            call(model,b,x,t,c)
    finally:
        CURRENT.reset(token)
    assert not model.last._forward_pre_hooks
    assert CAPTURE.get() is None


@pytest.mark.parametrize('changed',['uuid','size','dtype','weight','missing','patch','gradient','batch','reference'])
def test_call_identity_changes_do_not_reuse_history(native,changed):
    model=tiny_model(native[0])
    x,t,c=inputs(model)
    binding,session=setup_session(model,x,Config(warmup=0,tail=1,ridge=0,bootstrap=False))
    opts={'uuids':[uuid.UUID(int=1)],'cond_or_uncond':[0]}
    token=CURRENT.set(session)
    try:
        with torch.no_grad():
            for step in range(2):
                session.active_step=step
                call(model,binding,x,t,c,options=opts)
            session.active_step=2
            if changed=='uuid': opts['uuids']=[uuid.UUID(int=2)]
            if changed=='missing': opts['uuids']=[]
            if changed=='size': x=x[:,:,:3,:]
            if changed=='batch': x=x.repeat(2,1,1,1); t=t.repeat(2); c=c.repeat(2,1,1)
            if changed=='dtype': x=x.to(torch.bfloat16); c=c.to(torch.bfloat16); model.to(torch.bfloat16)
            if changed=='weight': session.weight_owner.current_weight_patches_uuid='new'
            if changed=='patch': opts['patches']={'attn1_patch':[]}
            refs=[torch.ones(1,2,4,4)] if changed=='reference' else None
            with torch.set_grad_enabled(changed=='gradient'):
                call(model,binding,x,t,c,refs,options=opts)
        assert session.counts['forecast']==0
        assert session.counts['actual']==3
    finally:
        CURRENT.reset(token)


def test_forecast_failure_retries_only_native(native,monkeypatch):
    from comfyui_spectrum_krea2.forecast import History
    model=tiny_model(native[0])
    monkeypatch.setattr(History,'predict',lambda *a: (_ for _ in ()).throw(ForecastUnavailable('bad prediction')))
    _,report=run(model)
    assert report['forecast']==0 and report['actual']==12
    assert any('bad prediction' in k for k in report['actual_reasons'])
    assert not model.last._forward_pre_hooks


def test_concurrent_contexts_ignore_other_capture_hooks(native):
    # A copied context simulates a second invocation on the same shared module.
    model=tiny_model(native[0])
    x,t,c=inputs(model)
    binding,session=setup_session(model,x)
    foreign=[]
    marker=object()
    handle=model.last.register_forward_pre_hook(lambda m,a: foreign.append(a[0]) if CAPTURE.get() is marker else None)
    token=CURRENT.set(session)
    try:
        with torch.no_grad():
            out=call(model,binding,x,t,c)
        assert not foreign and session.counts['forecast']==0
    finally:
        CURRENT.reset(token)
        handle.remove()


def test_nested_sampler_in_callback_has_independent_session(native):
    model=tiny_model(native[0])
    nested=[]
    def callback(step,*args):
        assert CURRENT.get() is None
        if step==0:
            _,report=run(model,steps=8)
            nested.append(report)
    _,report=run(model,callback=callback)
    assert report['actual']+report['forecast']==12
    assert nested[0]['actual']+nested[0]['forecast']==8
    assert report['forecast']>0 and nested[0]['forecast']>0
    assert CURRENT.get() is None


def test_failed_native_call_is_not_counted_as_completed(native,monkeypatch):
    model=tiny_model(native[0])
    x,t,c=inputs(model)
    binding,session=setup_session(model,x)
    session.disable('native test')
    def fail(*a,**kw):
        raise ValueError('native failure')
    monkeypatch.setattr(model.blocks[0],'forward',fail)
    token=CURRENT.set(session)
    try:
        with torch.no_grad(),pytest.raises(ValueError,match='native failure'):
            call(model,binding,x,t,c)
    finally:
        CURRENT.reset(token)
    assert session.counts['actual']==0


def test_turbo_early_warmup_builds_history_and_forecasts(native):
    model=tiny_model(native[0])
    _,report=run(model,Config(preset='turbo',warmup=1,tail=1),steps=8)
    assert report['fallback'] is None and report['forecast']>0
    assert report['actual']+report['forecast']==8
    assert report['effective_config']['warmup']==1
    assert report['effective_config']['tail']==1


@pytest.mark.parametrize('nonfinite',[False,True])
def test_prediction_failure_retains_only_valid_actual_history(native,monkeypatch,nonfinite):
    from comfyui_spectrum_krea2.forecast import History, ForecastNonfinite
    model=tiny_model(native[0])
    x,t,c=inputs(model)
    binding,session=setup_session(model,x,Config(warmup=0,tail=1,bootstrap=False))
    token=CURRENT.set(session)
    try:
        with torch.no_grad():
            for step in range(2):
                session.active_step=step
                call(model,binding,x,t,c)
            stream=next(iter(session.streams.values()))
            assert len(stream.history.features)==2
            def reject(*a,**kw):
                raise (ForecastNonfinite if nonfinite else ForecastUnavailable)('rejected test prediction')
            monkeypatch.setattr(History,'predict',reject)
            session.active_step=2
            call(model,binding,x,t,c)
            assert len(stream.history.features)==(1 if nonfinite else 3)
            assert session.counts['actual']==3
    finally:
        CURRENT.reset(token)


def test_replaced_sampler_entrypoint_is_rejected(native):
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling
    from comfyui_spectrum_krea2.sampling import validate_sampler
    sampler=KSAMPLER(sampling.sample_euler)
    executor=types.SimpleNamespace(class_obj=sampler,original=lambda *a:None)
    reason=validate_sampler(executor,None,torch.linspace(1,0,5),{})
    assert 'entrypoint' in reason


def test_non_native_sampler_container_is_identified(native):
    from comfyui_spectrum_krea2.sampling import validate_sampler
    executor=types.SimpleNamespace(class_obj=object())
    reason=validate_sampler(executor,None,torch.linspace(1,0,5),{})
    assert reason=='unsupported sampler container: builtins.object'


@pytest.mark.parametrize('variant',['optional','renamed','variadic'])
def test_sampler_signature_variants_preserve_native_and_allow_forecasting(native,monkeypatch,variant):
    from comfy.samplers import KSAMPLER
    from sampler_variants import wrap_sample
    model=tiny_model(native[0])
    torch.manual_seed(42)
    expected,_=run(model,Config(window=0))
    monkeypatch.setattr(KSAMPLER,'sample',wrap_sample(KSAMPLER.sample,variant))
    torch.manual_seed(42)
    actual,_=run(model,Config(window=0))
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    _,report=run(model,Config(preset='turbo',warmup=1,tail=1))
    assert report['fallback'] is None and report['forecast']>0
    assert report['actual']+report['forecast']==12


def test_signature_introspection_failure_only_affects_diagnostics(native,monkeypatch,caplog):
    import logging
    from comfy.samplers import KSAMPLER
    from sampler_variants import wrap_sample
    wrapped=wrap_sample(KSAMPLER.sample,'variadic')
    wrapped.__signature__='invalid introspection metadata'
    monkeypatch.setattr(KSAMPLER,'sample',wrapped)
    model=tiny_model(native[0])
    with caplog.at_level(logging.INFO):
        _,report=run(model,Config(preset='turbo',warmup=1,tail=1,debug=True))
    assert report['fallback'] is None and report['forecast']>0
    assert 'signature=<unavailable>' in caplog.text


def test_bootstrap_holds_first_actual_features_at_second_step(native):
    model=tiny_model(native[0])
    x,t0,c=inputs(model)
    binding,session=setup_session(model,x,Config(warmup=1,tail=1,bootstrap=True))
    token=CURRENT.set(session)
    try:
        with torch.no_grad():
            session.active_step=0
            call(model,binding,x,t0,c)
            stream=next(iter(session.streams.values()))
            held=stream.history.features[0].clone()
            session.active_step=1
            t1=torch.full_like(t0,.55)
            output=call(model,binding,x,t1,c)
            # The held transformer features are projected with the current timestep.
            torch.testing.assert_close(output,project(model,held,t1,x),atol=0,rtol=0)
            assert session.counts['forecast']==1 and session.counts['bootstrap']==1
            assert len(stream.history.features)==1  # forecasts never enter history
            session.active_step=2
            call(model,binding,x,t1,c)
            assert session.counts['actual']==2
    finally:
        CURRENT.reset(token)


def test_bootstrap_adds_the_second_step_forecast_to_short_turbo_runs(native):
    model=tiny_model(native[0])
    _,without=run(model,Config(preset='turbo',warmup=1,tail=1,bootstrap=False),steps=8)
    _,with_bootstrap=run(model,Config(preset='turbo',warmup=1,tail=1,bootstrap=True),steps=8)
    assert with_bootstrap['fallback'] is None
    assert with_bootstrap['bootstrap_forecast']==1 and without['bootstrap_forecast']==0
    assert with_bootstrap['effective_config']['bootstrap'] is True
    assert with_bootstrap['forecast']>=without['forecast']+1
    assert with_bootstrap['actual']+with_bootstrap['forecast']==8



@pytest.mark.parametrize("route_sequence, expected_reasons", [
    # Predicted and observed dense->Sol change is one transition event.
    (("dense", "sol", "sol"), {"numerical attention backend transition": 1}),
    # A routing prediction that fails remains observable as a distinct event.
    (("dense", "dense"), {
        "numerical attention backend transition": 1,
        "numerical attention route differed from the previous anchor": 1,
    }),
])
def test_sol_attention_route_history_invalidation_is_single_event(
        native, monkeypatch, route_sequence, expected_reasons):
    import comfyui_spectrum_krea2.adapter as adapter

    model = tiny_model(native[0])
    x, t, context = inputs(model)
    binding, session = setup_session(
        model, x, Config(preset="turbo", warmup=2, tail=1, bootstrap=False),
    )
    # This test is about the adapter's route reconciliation, not the
    # qualification of a separately installed attention patch.
    monkeypatch.setattr(adapter, "matches", lambda policy, options: True)

    class SimulatedSol:
        diffaid_window = None

        def diffaid_regime(self, options, x):
            return None

        def phase(self, x, context, refs, inner):
            return "dense" if session.counts["actual"] == 0 else "sol"

        def sol_status(self):
            count = session.counts["actual"]
            # First native call is dense. Later calls may or may not actually
            # use Sol; the mismatch case intentionally forces a dense result.
            realized = route_sequence[min(count, len(route_sequence) - 1)]
            return {
                "actual_evaluations": count,
                "sparse_calls": sum(1 for route in route_sequence[:count] if route == "sol"),
            }

    session.patch_policy = SimulatedSol()
    key = {"uuids": [uuid.UUID(int=1)], "cond_or_uncond": [0]}
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step in range(len(route_sequence)):
                session.active_step = step
                call(model, binding, x, t, context, options=key)
                stream = next(iter(session.streams.values()))
                # Never retain features from the old numerical attention
                # route once the first Sol actual has been witnessed.
                if step == 1:
                    assert len(stream.history.features) == 1
                    assert stream.actual_anchors == 1
            assert session.counts["actual"] == len(route_sequence)
            for reason, count in expected_reasons.items():
                assert session.reasons[reason] == count
            assert sum(
                count for reason, count in session.reasons.items()
                if reason.startswith("numerical attention")
            ) == sum(expected_reasons.values())
            assert session.disabled_reason is None
    finally:
        CURRENT.reset(token)
    assert not model.last._forward_pre_hooks



@pytest.mark.parametrize('remaining,expected_default,expected_relaxed', [
    (7, 1, 2),
    (8, 2, 3),
])
def test_krea_simple_high_resolution_schedule_guard_toggle(
        native, remaining, expected_default, expected_relaxed):
    # This is the native 18-step simple-scheduler tail used by
    # composition-lock handoffs, at 0.70 (7) and 0.72 (8).
    # ComfyUI's ModelSamplingFlux uses mu=1.15 and a 10,000-element
    # shifted sigma table. The native 'simple' scheduler reads table entries
    # from the end at int(i * 10000/18). Reproduce those exact FP32 values
    # here without importing unrelated ComfyUI host dependencies.
    import math
    shift = math.exp(1.15)
    full = []
    for i in range(18):
        t = (10000 - int(i * (10000 / 18))) / 10000
        full.append(shift * t / (1 - t + shift * t))
    full = torch.tensor(full + [0.], dtype=torch.float32)
    sigmas = full[-(remaining + 1):]
    model = tiny_model(native[0])
    baseline_config = dict(preset='turbo', warmup=2, tail=1,
                           window=1, bootstrap=False)
    reports = {}
    for name, overrides in (
        ('default', {}),
        ('relaxed', {'max_extrapolation_span_ratio': 1.5}),
        ('disabled', {'extrapolation_guard_enabled': False}),
    ):
        _, report = run(model, Config(**baseline_config, **overrides),
                        steps=remaining, sigmas=sigmas)
        assert report['fallback'] is None, report
        assert report['outer_steps'] == remaining, report
        assert report['actual'] + report['forecast'] == remaining, report
        assert report['bootstrap_forecast'] == 0, report
        assert report['effective_config']['extrapolation_guard_enabled'] == (
            name != 'disabled')
        assert report['effective_config']['max_extrapolation_span_ratio'] == (
            1.5 if name == 'relaxed' else 0.5)
        assert report['actual_reasons'].get('numerical attention backend transition', 0) == 0
        reports[name] = report
    assert reports['default']['forecast'] == expected_default, reports
    assert reports['relaxed']['forecast'] == expected_relaxed, reports
    assert reports['disabled']['forecast'] == expected_relaxed, reports
    assert reports['default']['actual_reasons'].get(
        'forecast rejected: extrapolation exceeds half the retained history span') == 2
    for name in ('relaxed', 'disabled'):
        assert not any('extrapolation exceeds' in reason
                       for reason in reports[name]['actual_reasons'])

    for scope, guarded_stages in (
        ("all", {"planner", "highres", None}),
        ("planner_only", {"planner", None}),
        ("highres_only", {"highres", None}),
    ):
        config = Config(**baseline_config, extrapolation_guard_scope=scope)
        for stage in ("planner", "highres", None):
            _, report = run(model, config, steps=remaining, sigmas=sigmas, stage=stage)
            guarded = stage in guarded_stages
            assert report["stage"] == (stage or "standalone")
            assert report["effective_config"]["extrapolation_guard_enabled"] is guarded
            assert report["forecast"] == (expected_default if guarded else expected_relaxed), report
        assert config.extrapolation_guard_enabled is True

    _, disabled = run(model, Config(**baseline_config, extrapolation_guard_scope="planner_only",
                                   extrapolation_guard_enabled=False),
                      steps=remaining, sigmas=sigmas, stage="planner")
    assert disabled["forecast"] == expected_relaxed
    assert disabled["effective_config"]["extrapolation_guard_enabled"] is False


@pytest.mark.parametrize('sampler_name', ['sample_res_multistep', 'sample_gradient_estimation',
    'sample_deis', 'sample_ipndm', 'sample_ipndm_v'])
def test_new_solver_exact_native_parity_when_forecasting_disabled(native, sampler_name):
    model = tiny_model(native[0])
    torch.manual_seed(31415)
    original, _ = run(model, Config(window=0), steps=20, sampler_name=sampler_name)
    torch.manual_seed(31415)
    actual, report = run(model, Config(preset='turbo', warmup=2, tail=1,
                                      window=0, extrapolation_guard_enabled=False),
                         steps=20, sampler_name=sampler_name)
    torch.testing.assert_close(actual, original, atol=0, rtol=0)
    assert report['fallback'] is None and report['forecast'] == 0
    assert report['actual'] == 20


@pytest.mark.parametrize('sampler_name,options', [
    ('sample_res_multistep', {'noise_sampler': object()}),
    ('sample_res_multistep', {'s_noise': 2.0}),
    ('sample_gradient_estimation', {'cfg_pp': True}),
    ('sample_gradient_estimation', {'ge_gamma': 1.0}),
    ('sample_deis', {'max_order': 2}),
    ('sample_deis', {'deis_mode': 'rhoab'}),
    ('sample_ipndm', {'max_order': 2}),
    ('sample_ipndm_v', {'max_order': 3}),
    ('sample_er_sde', {'max_stage': 4}),
    ('sample_er_sde', {'s_noise': float('nan')}),
    ('sample_er_sde', {'noise_scaler': 'invalid'}),
])
def test_solver_parameter_overrides_are_native_fallback(native, sampler_name, options):
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling
    from comfyui_spectrum_krea2.sampling import validate_sampler
    sampler = KSAMPLER(getattr(sampling, sampler_name), extra_options=options)
    executor = types.SimpleNamespace(class_obj=sampler, original=sampler.sample)
    reason = validate_sampler(executor, None, torch.linspace(1, 0, 4),
                              {'model_options': {}})
    expected = 'unverified ER-SDE options' if sampler_name == 'sample_er_sde' else 'unverified sampler options'
    assert reason == expected


def test_res_delegate_source_mismatch_disables_forecasting(native, monkeypatch):
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling
    from comfyui_spectrum_krea2.sampling import validate_sampler
    sampler = KSAMPLER(sampling.sample_res_multistep)
    executor = types.SimpleNamespace(class_obj=sampler, original=sampler.sample)
    monkeypatch.setattr(sampling, 'res_multistep', lambda *args, **kw: None)
    assert validate_sampler(executor, None, torch.linspace(1, 0, 4),
                            {'model_options': {}}) == 'native RES Multistep solver source contract changed'


@pytest.mark.parametrize('sampler_name', ['sample_res_multistep', 'sample_gradient_estimation',
    'sample_deis', 'sample_ipndm', 'sample_ipndm_v'])
def test_new_solver_20_step_turbo_forecast_counts(native, sampler_name):
    model = tiny_model(native[0])
    config = Config(preset='turbo', warmup=2, tail=1,
                    extrapolation_guard_enabled=False, bootstrap=False)
    _, report = run(model, config, steps=20, sampler_name=sampler_name)
    assert report['fallback'] is None, report
    assert report['actual'] == 11 and report['forecast'] == 9, report
    _, second = run(model, config, steps=20, sampler_name=sampler_name)
    assert second['actual'] == report['actual']
    assert second['forecast'] == report['forecast']
    assert CURRENT.get() is None and not model.last._forward_pre_hooks



def test_legacy_native_without_new_solvers_remains_compatible(native, monkeypatch):
    from comfy.k_diffusion import sampling
    for name in ("sample_res_multistep", "sample_gradient_estimation",
                 "res_multistep", "sample_deis", "sample_ipndm", "sample_ipndm_v"):
        monkeypatch.delattr(sampling, name, raising=False)
    model = tiny_model(native[0])
    _, report = run(model, Config(preset='turbo', warmup=2, tail=1,
                                  extrapolation_guard_enabled=False),
                    steps=12, sampler_name="sample_euler")
    assert report['fallback'] is None, report
    assert report['forecast'] > 0



@pytest.mark.parametrize("helper_name", [
    "get_deis_coeff_list", "edm2t", "cal_poly", "cal_intergrand", "t2alpha_fn",
])
def test_deis_coefficient_contract_mismatch_fails_closed(native, monkeypatch, helper_name):
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling
    from comfyui_spectrum_krea2.sampling import validate_sampler
    monkeypatch.setattr(sampling.deis, helper_name, lambda *a, **kw: None)
    sampler = KSAMPLER(sampling.sample_deis)
    executor = types.SimpleNamespace(class_obj=sampler, original=sampler.sample)
    reason = validate_sampler(executor, None, torch.linspace(1, 0, 4),
                              {"model_options": {}})
    assert reason == "native DEIS coefficient source contract changed"


@pytest.mark.parametrize("sampler_name", ["sample_deis", "sample_ipndm", "sample_ipndm_v"])
def test_alternative_multistep_solvers_20_step_determinism_and_parity(native, sampler_name):
    model = tiny_model(native[0])
    cfg = Config(preset="turbo", warmup=2, tail=1, bootstrap=False,
                 extrapolation_guard_enabled=False)
    torch.manual_seed(724)
    output, report = run(model, cfg, steps=20, sampler_name=sampler_name)
    assert report["fallback"] is None, report
    assert (report["actual"], report["forecast"]) == (11, 9), report
    torch.manual_seed(724)
    repeat, repeated = run(model, cfg, steps=20, sampler_name=sampler_name)
    torch.testing.assert_close(repeat, output, atol=0, rtol=0)
    assert repeated["actual"] == 11 and repeated["forecast"] == 9
    assert not model.last._forward_pre_hooks and CURRENT.get() is None



def test_er_sde_native_stochastic_history_and_ode_options(native):
    model = tiny_model(native[0])
    cfg = Config(preset='turbo', warmup=2, tail=1, bootstrap=False,
                 extrapolation_guard_enabled=False)
    for opts in (
        {'max_stage': 3, 's_noise': 1.0},
        {'max_stage': 2, 's_noise': 0.0, 'noise_scaler': lambda t: t},
    ):
        torch.manual_seed(123456)
        first, report = run(model, cfg, steps=20, sampler_name='sample_er_sde',
                            sampler_options=opts)
        assert report['fallback'] is None, report
        assert report['actual'] + report['forecast'] == 20
        assert report['forecast'] > 0
        torch.manual_seed(123456)
        again, second = run(model, cfg, steps=20, sampler_name='sample_er_sde',
                            sampler_options=opts)
        torch.testing.assert_close(first, again, atol=0, rtol=0)
        assert second['actual'] == report['actual']
        assert second['forecast'] == report['forecast']
        torch.manual_seed(123456)
        original, unwrapped = run(model, Config(window=0), steps=20, sampler_name='sample_er_sde',
                                  sampler_options=opts, wrapped=False)
        assert unwrapped is None  # no Spectrum session took part
        torch.manual_seed(123456)
        native_path, native_report = run(model, Config(window=0), steps=20,
                                        sampler_name='sample_er_sde', sampler_options=opts)
        torch.testing.assert_close(original, native_path, atol=0, rtol=0)
        assert native_report['forecast'] == 0 and native_report['fallback'] is None
    assert CURRENT.get() is None and not model.last._forward_pre_hooks


@pytest.mark.parametrize('helper', ['sigma_to_half_log_snr', 'offset_first_sigma_for_snr'])
def test_er_sde_sigma_contract_mismatch_disables_forecasting(native, monkeypatch, helper):
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling
    from comfyui_spectrum_krea2.sampling import validate_sampler
    sampler = KSAMPLER(sampling.sample_er_sde)
    executor = types.SimpleNamespace(class_obj=sampler, original=sampler.sample)
    monkeypatch.setattr(sampling, helper, lambda *a, **kw: None)
    assert validate_sampler(executor, None, torch.linspace(1, 0, 5),
                            {'model_options': {}}) == 'native ER-SDE sigma conversion source contract changed'



@pytest.mark.parametrize('name,pece',[
    ('sample_sa_solver', False),
    ('sample_sa_solver', True),
    ('sample_sa_solver_pece', True),
])
@pytest.mark.parametrize('split',[False,True])
@pytest.mark.parametrize('stochastic',[False,True])
def test_sa_solver_native_predictor_and_pece_corrector(native,name,pece,split,stochastic):
    """PECE's second denoiser call occurs *after* the outer-step callback.

    Forecast only first (predictor) calls; correction calls must remain
    numerical native, including when the predictor was forecast.
    """
    model=tiny_model(native[0])
    options={'predictor_order':3,'corrector_order':4,
             'tau_func':(lambda sigma: .6 if stochastic else 0.),
             's_noise':.5 if stochastic else 0.}
    if name == 'sample_sa_solver':
        options['use_pece']=pece
    steps=12
    torch.manual_seed(1234)
    accelerated,report=run(
        model,Config(preset='turbo',warmup=2,tail=1,bootstrap=False,
                     extrapolation_guard_enabled=False),
        steps=steps,split=split,sampler_name=name,sampler_options=options)
    correction=(steps-1) if pece else 0
    multiplier=2 if split else 1
    assert report['fallback'] is None, report
    assert report['outer_steps']==steps
    assert report['pece_corrector_calls']==correction
    assert report['pece_corrector_evaluations']==correction*multiplier
    assert report['forecast']>0
    assert report['denoiser_calls']==(steps+correction)*multiplier
    assert report['actual']+report['forecast']==(steps+correction)*multiplier
    # Forecasts are isolated from SA history; on stochastic inputs SA consumes
    # an actual-anchor dense output instead of the increment-blind forecast.
    assert report['sa_ephemeral_forecasts']==report['forecast']//multiplier
    assert (report['sa_dense_outputs']>0)==stochastic
    torch.manual_seed(1234)
    same,repeated=run(
        model,Config(preset='turbo',warmup=2,tail=1,bootstrap=False,
                     extrapolation_guard_enabled=False),
        steps=steps,split=split,sampler_name=name,sampler_options=options)
    torch.testing.assert_close(accelerated,same,atol=0,rtol=0)
    assert repeated['pece_corrector_evaluations']==correction*multiplier
    torch.manual_seed(1234)
    native_result,baseline=run(model,Config(window=0),steps=steps,split=split,
                               sampler_name=name,sampler_options=options)
    torch.manual_seed(1234)
    native_again,baseline_again=run(model,Config(window=0),steps=steps,split=split,
                                   sampler_name=name,sampler_options=options)
    torch.testing.assert_close(native_result,native_again,atol=0,rtol=0)
    assert baseline['forecast']==0 and baseline['fallback'] is None
    assert baseline_again['pece_corrector_evaluations']==correction*multiplier
    assert CURRENT.get() is None and not model.last._forward_pre_hooks


@pytest.mark.parametrize('name,pece',[('sample_sa_solver_pece',None),('sample_sa_solver',True)])
@pytest.mark.parametrize('split',[False,True])
@pytest.mark.parametrize('policy',['balanced','balanced_detail'])
def test_sa_pece_balanced_policy_skips_predicted_phases(native,name,pece,split,policy):
    model=tiny_model(native[0])
    options={'predictor_order':3,'corrector_order':4,'tau_func':lambda sigma:.6,'s_noise':.5}
    if pece is not None:
        options['use_pece']=pece
    steps=12
    config=Config(preset='turbo',warmup=2,tail=1,bootstrap=False,
                  extrapolation_guard_enabled=False,sa_pece_forecast_policy=policy)
    torch.manual_seed(77)
    result,report=run(model,config,steps=steps,split=split,sampler_name=name,sampler_options=options)
    multiplier=2 if split else 1
    assert report['fallback'] is None, report
    assert report['sa_pece_forecast_policy']==policy
    if policy == 'balanced_detail':
        assert report['sa_dense_modes']['soft_extrapolation'] > 0, report
    assert report['sa_pece_skipped_predictions']==(steps-2)*multiplier
    # Two actual predicted phases, then exact corrections for every later step.
    assert report['actual']==(2+steps-1)*multiplier, report
    assert report['pece_corrector_evaluations']==(steps-1)*multiplier
    assert torch.isfinite(result).all()
    torch.manual_seed(77)
    again,_=run(model,config,steps=steps,split=split,sampler_name=name,sampler_options=options)
    torch.testing.assert_close(result,again,atol=0,rtol=0)
    assert CURRENT.get() is None and not model.last._forward_pre_hooks


@pytest.mark.parametrize('options',[{'predictor_order':0},{'corrector_order':7},
                                    {'s_noise':float('nan')},
                                    {'use_pece':'true'},{'unknown_override':1}])
def test_sa_solver_rejects_unreviewed_options(native,options):
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling
    from comfyui_spectrum_krea2.sampling import validate_sampler
    sampler=KSAMPLER(sampling.sample_sa_solver,extra_options=options)
    executor=types.SimpleNamespace(class_obj=sampler,original=sampler.sample)
    reason=validate_sampler(executor,None,torch.linspace(1,0,5),{'model_options':{}})
    assert reason in ('invalid SA-Solver options','unverified SA-Solver options')




@pytest.mark.parametrize('name',['sample_sa_solver','sample_sa_solver_pece'])
def test_sa_native_only_scope_preserves_exact_solver_and_does_not_leak(native,name):
    from comfyui_spectrum_krea2.runtime import FORCE_NATIVE
    model=tiny_model(native[0])
    options={'tau_func':lambda sigma:0.,'s_noise':0.}
    torch.manual_seed(712)
    baseline,baseline_report=run(model,Config(window=0),steps=12,
                                 sampler_name=name,sampler_options=options)
    assert baseline_report['forecast']==0 and baseline_report['native_only'] is False
    token=FORCE_NATIVE.set(True)
    try:
        torch.manual_seed(712)
        selected,report=run(model,Config(preset='turbo',warmup=2,tail=1,
                                        extrapolation_guard_enabled=False),
                            steps=12,sampler_name=name,sampler_options=options)
        assert report['native_only'] is True and report['forecast']==0
        assert report['peak_history_bytes'] == 0
        assert report['fallback'] is None
        torch.testing.assert_close(selected,baseline,rtol=0,atol=0)
        # The SA-only scope must not suppress unrelated nested samplers.
        _,other=run(model,Config(preset='turbo',warmup=2,tail=1,
                                 extrapolation_guard_enabled=False),
                    steps=12,sampler_name='sample_euler')
        assert other['native_only'] is False and other['forecast'] > 0
    finally:
        FORCE_NATIVE.reset(token)
    assert FORCE_NATIVE.get() is False
    torch.manual_seed(712)
    _,enabled=run(model,Config(preset='turbo',warmup=2,tail=1,
                               extrapolation_guard_enabled=False),
                  steps=12,sampler_name=name,sampler_options=options)
    assert enabled['native_only'] is False
    assert enabled['forecast']>0
    _,euler=run(model,Config(preset='turbo',warmup=2,tail=1,
                             extrapolation_guard_enabled=False),
                steps=12,sampler_name='sample_euler')
    assert euler['native_only'] is False and euler['forecast'] > 0
    assert CURRENT.get() is None and not model.last._forward_pre_hooks


@pytest.mark.parametrize('name,options', [
    ('sample_euler', {}),
    ('sample_er_sde', {'max_stage': 3, 's_noise': 1.0}),
])
def test_native_only_scope_preserves_non_sa_solver_and_restores_forecasts(native,name,options):
    from comfyui_spectrum_krea2.runtime import FORCE_NATIVE, FORCE_NATIVE_ALL_SAMPLERS
    assert FORCE_NATIVE.get() is False
    model=tiny_model(native[0])
    cfg=Config(preset='turbo',warmup=2,tail=1,extrapolation_guard_enabled=True)
    torch.manual_seed(422)
    baseline,_=run(model,Config(window=0),steps=14,
                   sampler_name=name,sampler_options=options)
    token=FORCE_NATIVE_ALL_SAMPLERS.set(True)
    try:
        torch.manual_seed(422)
        selected,report=run(model,cfg,steps=14,sampler_name=name,
                            sampler_options=options)
        torch.testing.assert_close(selected,baseline,rtol=0,atol=0)
        assert report['native_only'] is True
        assert report['actual'] == 14 and report['forecast'] == 0
        assert report['fallback'] is None and report['peak_history_bytes'] == 0
    finally:
        FORCE_NATIVE_ALL_SAMPLERS.reset(token)
    assert FORCE_NATIVE_ALL_SAMPLERS.get() is False
    torch.manual_seed(422)
    _,enabled=run(model,cfg,steps=14,sampler_name=name,sampler_options=options)
    assert enabled['native_only'] is False and enabled['forecast'] > 0
    assert CURRENT.get() is None and not model.last._forward_pre_hooks


def test_sa_solver_modified_helper_forces_native_fallback(native,monkeypatch):
    from comfy.samplers import KSAMPLER
    from comfy.k_diffusion import sampling,sa_solver
    from comfyui_spectrum_krea2.sampling import validate_sampler
    original=sa_solver.compute_stochastic_adams_b_coeffs
    monkeypatch.setattr(sa_solver,'compute_stochastic_adams_b_coeffs',
                        lambda *a,**kw: torch.ones(1))
    sampler=KSAMPLER(sampling.sample_sa_solver,extra_options={'tau_func':lambda _:0.})
    executor=types.SimpleNamespace(class_obj=sampler,original=sampler.sample)
    assert validate_sampler(executor,None,torch.linspace(1,0,5),
                            {'model_options':{}}) == 'native SA-Solver coefficient or tau source contract changed'



@pytest.mark.parametrize('mutation', ['weight', 'conditioning', 'final_layer_hook'])
def test_sa_pece_skip_rechecks_live_numerical_contract(native, mutation):
    """A solver-owned placeholder must not bypass the regular forecast guards."""
    model = tiny_model(native[0])
    x, timestep, context = inputs(model)
    binding, session = setup_session(model, x)
    session.active_step = 3
    session.solver_skip = True
    opts = {'uuids': [uuid.UUID(int=1)], 'cond_or_uncond': [0]}
    handle = None
    if mutation == 'weight':
        session.weight_owner.current_weight_patches_uuid = 'changed'
    elif mutation == 'conditioning':
        opts['uuids'] = []
    else:
        handle = model.last.register_forward_hook(lambda mod, args, output: None)
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            expected = model(x, timestep, context)
            got = call(model, binding, x, timestep, context, options=opts)
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
        assert session.disabled_reason is not None
        assert 'SA-PECE skip qualification changed' in session.disabled_reason
        assert session.counts['forecast'] == 0
        assert session.counts['pece_solver_skip'] == 0
        assert session.counts['actual'] == 1
        assert not session.served_forecast
    finally:
        CURRENT.reset(token)
        if handle is not None:
            handle.remove()
    assert not model.last._forward_pre_hooks


def test_sa_pece_skip_rejects_partial_cfg_branch_mutation(native):
    """Do not discard a mixed skipped/native CFG pair as one forecast."""
    model = tiny_model(native[0])
    x, timestep, context = inputs(model)
    binding, session = setup_session(model, x)
    session.active_step = 3
    session.solver_skip = True
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            skipped = call(model, binding, x, timestep, context)
            assert torch.equal(skipped, torch.zeros_like(x))
            assert session.served_forecast
            assert session.counts['pece_solver_skip'] == 1
            with pytest.raises(RuntimeError, match='SA-PECE partial predicted-phase skip'):
                call(model, binding, x, timestep, context,
                     options={'uuids': [], 'cond_or_uncond': [0]})
        assert session.counts['actual'] == 0
    finally:
        CURRENT.reset(token)
    assert not model.last._forward_pre_hooks


def _diffaid_policy(window):
    import diffaid_reference
    from comfyui_spectrum_krea2.qualified_patches import DiffAidWindow, QualifiedPatches
    config = types.SimpleNamespace(sigma_start=window[0], sigma_end=window[1], sigma_ramp=window[2])
    owner = types.SimpleNamespace(config=config)
    return QualifiedPatches(diffaid_window=DiffAidWindow(
        owner, config, tuple(window), diffaid_reference.STATE_KEY,
        diffaid_reference._coerce_batch_value, diffaid_reference._sigma_window_gain))


def _diffaid_options(normalized_sigma):
    import diffaid_reference
    return {'uuids': [uuid.UUID(int=1)], 'cond_or_uncond': [0],
            diffaid_reference.STATE_KEY: {'normalized_sigma': torch.tensor([normalized_sigma])}}


@pytest.mark.parametrize('normalized, transition', [
    # Diff-Aid inactive above 0.6, then active: the window opens at step 3.
    ((0.95, 0.85, 0.75, 0.5, 0.3), 3),
    # No gain change: forecasts follow the ordinary schedule.
    ((0.5, 0.45, 0.4, 0.35, 0.3), None),
])
def test_diffaid_window_transition_starts_fresh_forecast_history(native, monkeypatch, normalized, transition):
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = inputs(model)
    # The guard would reject the wide test-coordinate extrapolation at step 2.
    binding, session = setup_session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False,
                                                      extrapolation_guard_enabled=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _diffaid_policy((0.0, 0.6, 0.0))
    served = []
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step, value in enumerate(normalized):
                session.active_step = step
                before = session.counts['forecast']
                call(model, binding, x, t, context, options=_diffaid_options(value))
                served.append(session.counts['forecast'] > before)
                stream = next(iter(session.streams.values()))
                assert stream.diffaid_regime == ((1.0,) if value <= 0.6 else (0.0,))
                if step == transition:
                    # Only the exact actual of the new regime is retained.
                    assert not served[-1]
                    assert len(stream.history.features) == 1 and stream.last_actual == step
    finally:
        CURRENT.reset(token)
    assert session.disabled_reason is None
    # Steps 0-1 are warmup and 4 is the tail; step 2 forecasts in both cases.
    assert served[2]
    if transition is None:
        assert 'Diff-Aid sigma-window transition' not in session.reasons
        assert session.anchor_regime_start == 0
    else:
        assert session.reasons['Diff-Aid sigma-window transition'] == 1
        assert session.anchor_regime_start == transition
    assert not model.last._forward_pre_hooks


def test_diffaid_window_transition_blocks_sa_pece_solver_skip(native, monkeypatch):
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = inputs(model)
    binding, session = setup_session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _diffaid_policy((0.0, 0.6, 0.0))
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            session.active_step = 0
            call(model, binding, x, t, context, options=_diffaid_options(0.9))
            # Same gain: the solver-owned skip proceeds.
            session.active_step, session.solver_skip, session.served_forecast = 1, True, False
            out = call(model, binding, x, t, context, options=_diffaid_options(0.8))
            assert session.served_forecast and session.counts['pece_solver_skip'] == 1
            assert torch.count_nonzero(out) == 0
            # New gain: the evaluation is a native actual, not a skip.
            actual = session.counts['actual']
            session.active_step, session.served_forecast = 2, False
            expected = model(x, t, context)
            out = call(model, binding, x, t, context, options=_diffaid_options(0.5))
            assert not session.served_forecast and session.counts['pece_solver_skip'] == 1
            assert session.counts['actual'] == actual + 1
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            assert session.diffaid_regime == (1.0,) and session.anchor_regime_start == 2
            # A gain change after another branch was already skipped cannot be
            # reconciled; it fails loudly instead of mixing operators.
            session.active_step, session.served_forecast = 3, True
            with pytest.raises(RuntimeError, match='Diff-Aid sigma-window transition'):
                call(model, binding, x, t, context, options=_diffaid_options(0.7))
            assert session.disabled_reason is None
    finally:
        session.solver_skip = False
        CURRENT.reset(token)

def test_diffaid_sa_pece_window_transition_forces_all_split_cfg_branches_native(native, monkeypatch):
    """Never mix a native first CFG branch with a skipped second one at a gain boundary."""
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, timestep, context = inputs(model)
    binding, session = setup_session(model, x)
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _diffaid_policy((0.0, 0.6, 0.0))
    first = _diffaid_options(0.9)
    second = {**first, 'uuids': [uuid.UUID(int=2)], 'cond_or_uncond': [1]}
    new_first = _diffaid_options(0.5)
    new_second = {**second,
                  'diffaid_runtime_state': {'normalized_sigma': torch.tensor([0.5])}}
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            session.active_step = 0
            call(model, binding, x, timestep, context, options=first)
            call(model, binding, x, timestep, context, options=second)
            assert session.counts['actual'] == 2

            # The first branch opens the Diff-Aid window. The second branch
            # must not skip simply because the first has updated session gain.
            session.active_step = 1
            session.solver_skip = True
            first_expected = model(x, timestep, context)
            first_got = call(model, binding, x, timestep, context, options=new_first)
            torch.testing.assert_close(first_got, first_expected, atol=0, rtol=0)
            assert session.force_native_step == 1
            second_got = call(model, binding, x, timestep, context, options=new_second)
            torch.testing.assert_close(second_got, first_expected, atol=0, rtol=0)
            assert session.counts['actual'] == 4
            assert session.counts['pece_solver_skip'] == 0
            assert not session.served_forecast
            assert session.anchor_regime_start == 1

            # The native-only decision is step-scoped; the following stable
            # step may again use the solver-owned predicted-phase skip.
            session.active_step = 2
            skipped_first = call(model, binding, x, timestep, context, options=new_first)
            skipped_second = call(model, binding, x, timestep, context, options=new_second)
            assert torch.count_nonzero(skipped_first) == 0
            assert torch.count_nonzero(skipped_second) == 0
            assert session.counts['pece_solver_skip'] == 2
    finally:
        session.solver_skip = False
        CURRENT.reset(token)
    assert not model.last._forward_pre_hooks


def test_diffaid_transition_on_new_stream_resets_global_dense_history(native, monkeypatch):
    """A new CFG stream must still advance SA's global dense-output regime boundary."""
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, timestep, context = inputs(model)
    binding, session = setup_session(model, x)
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _diffaid_policy((0.0, 0.6, 0.0))
    first = _diffaid_options(0.9)
    second = {**_diffaid_options(0.5), 'uuids': [uuid.UUID(int=2)],
              'cond_or_uncond': [1]}
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            session.active_step = 0
            call(model, binding, x, timestep, context, options=first)
            assert session.anchor_regime_start == 0
            session.active_step = 2
            call(model, binding, x, timestep, context, options=second)
            assert session.anchor_regime_start == 2
            assert session.reasons['Diff-Aid sigma-window transition'] == 1
    finally:
        CURRENT.reset(token)
    assert not model.last._forward_pre_hooks


def test_returning_stream_is_actual_at_a_anchor_regime_start(native, monkeypatch):
    # A stream whose retained gain already equals the new gain (it was not
    # evaluated during a short window) must still be actual at the step where
    # another stream started the new regime.
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = inputs(model)
    binding, session = setup_session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False,
                                                      extrapolation_guard_enabled=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _diffaid_policy((0.0, 0.6, 0.0))
    def opts(uuid_int, value):
        o = _diffaid_options(value)
        o['uuids'] = [uuid.UUID(int=uuid_int)]
        return o
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step, value in enumerate((0.95, 0.85)):
                session.active_step = step
                call(model, binding, x, t, context, options=opts(1, value))
            returning = session.streams[next(iter(session.streams))]
            # Another stream runs inside a different gain, then the window closes.
            session.diffaid_regime = (1.0,)
            session.active_step = 2
            before = session.counts['forecast']
            call(model, binding, x, t, context, options=opts(1, 0.75))
            assert session.anchor_regime_start == 2
            assert session.counts['forecast'] == before
            assert returning.last_actual == 2
            assert session.reasons['Diff-Aid sigma-window transition'] == 1
    finally:
        CURRENT.reset(token)


class _RoutePolicy:
    """Patch policy stub predicting a dense first evaluation, then Sol."""
    diffaid_window = None

    def __init__(self, session):
        self.session = session

    def diffaid_regime(self, options, x):
        return None

    def phase(self, x, context, refs, inner):
        return "dense" if self.session.counts["actual"] == 0 else "sol"

    def sol_status(self):
        count = self.session.counts["actual"]
        return {"actual_evaluations": count, "sparse_calls": max(0, count - 1)}


def test_sa_pece_skip_is_actual_at_an_attention_route_transition(native, monkeypatch):
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = inputs(model)
    binding, session = setup_session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _RoutePolicy(session)
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            session.active_step = 0
            call(model, binding, x, t, context)
            assert session.attention_route == "dense"
            # max_speed-style skip at the first sparse step: must run natively.
            session.active_step, session.solver_skip, session.served_forecast = 1, True, False
            expected = model(x, t, context)
            out = call(model, binding, x, t, context)
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            assert not session.served_forecast and session.counts['pece_solver_skip'] == 0
            assert session.attention_route == "sol" and session.anchor_regime_start == 1
            # Same route afterwards: the skip proceeds.
            session.active_step, session.served_forecast = 2, False
            out = call(model, binding, x, t, context)
            assert session.served_forecast and session.counts['pece_solver_skip'] == 1
            assert torch.count_nonzero(out) == 0
            assert session.disabled_reason is None
    finally:
        session.solver_skip = False
        CURRENT.reset(token)


def test_model_function_wrapper_replacement_disables_forecasting(native):
    model = tiny_model(native[0])
    x, t, context = inputs(model)
    binding, session = setup_session(model, x)
    admitted = object()
    session.model_function_wrapper = admitted
    executor = lambda x, t, model_options, seed: x
    token = CURRENT.set(session)
    try:
        session.step = 0
        binding.predict(executor, x, t, {"model_function_wrapper": admitted})
        assert session.disabled_reason is None
        session.step, session.predict_calls = 1, 0
        binding.predict(executor, x, t, {"model_function_wrapper": object()})
        assert session.disabled_reason == "model function wrapper changed during sampling"
    finally:
        CURRENT.reset(token)


@pytest.mark.parametrize('key', ['timestep_start', 'timestep_end'])
def test_sa_solver_with_timestep_ranged_conditioning_falls_back(native, key):
    model = tiny_model(native[0])
    cfg = Config(preset='turbo', warmup=2, tail=1, bootstrap=False, extrapolation_guard_enabled=False)
    conds = {'positive': [{key: 0.5}], 'negative': []}
    _, report = run(model, cfg, steps=12, sampler_name='sample_sa_solver', conds=conds,
                    sampler_options={'tau_func': lambda sigma: .6, 's_noise': .5})
    assert report['fallback'] == "timestep-ranged conditioning is not forecast-enabled with SA-Solver"
    assert report['forecast'] == 0
    # Other solvers key forecast history by conditioning identity and keep forecasting.
    _, euler = run(model, cfg, steps=12, sampler_name='sample_euler', conds=conds)
    assert euler['fallback'] is None and euler['forecast'] > 0


def test_pece_correction_route_change_starts_a_new_anchor_regime(native, monkeypatch):
    # A native PECE correction replaces its step's anchor. If it realizes a
    # different Sol route than the predictor anchors, older anchors must not
    # feed SA dense output, and the next skip must not assume the old route.
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = inputs(model)
    binding, session = setup_session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    class Policy(_RoutePolicy):
        def phase(self, x, context, refs, inner):
            return "dense"

        def sol_status(self):
            # Predictors 0 and 1 run dense; the third actual (the step-1
            # correction) runs sparse.
            count = self.session.counts["actual"]
            return {"actual_evaluations": count, "sparse_calls": max(0, count - 2)}

    session.patch_policy = Policy(session)
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step in (0, 1):
                session.active_step = step
                call(model, binding, x, t, context)
            assert session.attention_route == "dense" and session.anchor_regime_start == 0
            session.active_step, session.correction_step = None, 1
            call(model, binding, x, t, context)
            session.correction_step = None
            assert session.attention_route == "sol"
            assert session.anchor_regime_start == 1
            assert session.disabled_reason is None
    finally:
        CURRENT.reset(token)


def test_split_cfg_correction_with_mixed_routes_is_not_a_same_route_anchor(native, monkeypatch):
    # Two CFG branches of one PECE correction realize different Sol routes
    # (dense, then sparse). Their combined anchor belongs to neither regime:
    # the next step starts a new regime and its solver-owned skip runs natively.
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = inputs(model)
    binding, session = setup_session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)

    class Policy(_RoutePolicy):
        def phase(self, x, context, refs, inner):
            return "dense" if self.session.counts["actual"] < 3 else "sol"

        def sol_status(self):
            # Actuals 1-3 run dense; the fourth (second correction branch) runs sparse.
            count = self.session.counts["actual"]
            return {"actual_evaluations": count, "sparse_calls": max(0, count - 3)}

    session.patch_policy = Policy(session)
    branch = lambda b: {'uuids': [uuid.UUID(int=b + 1)], 'cond_or_uncond': [b]}
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step in (0, 1):
                session.active_step = step
                call(model, binding, x, t, context, options=branch(0))
            session.active_step, session.correction_step = None, 1
            call(model, binding, x, t, context, options=branch(0))   # dense
            call(model, binding, x, t, context + 1, options=branch(1))  # sparse
            session.correction_step = None
            assert session.attention_route == "sol"
            assert session.anchor_regime_start == 2
            assert session.reasons["mixed attention routes within one evaluation"] == 1
            # Same route as the last branch, but the new regime has no actual
            # anchor yet: the skip must run the model.
            session.active_step, session.solver_skip, session.served_forecast = 2, True, False
            call(model, binding, x, t, context, options=branch(0))
            assert not session.served_forecast and session.counts['pece_solver_skip'] == 0
            assert session.disabled_reason is None
    finally:
        session.solver_skip = False
        CURRENT.reset(token)


def test_graph_replay_does_not_inherit_prefetch_qualification(native, monkeypatch):
    from comfyui_spectrum_krea2.adapter import call_contract
    model = tiny_model(native[0])
    x, _, context = inputs(model)
    _, session = setup_session(model, x)
    monkeypatch.setattr(model, "diffusion_graphs", True, raising=False)
    options = {"uuids": [uuid.UUID(int=1)], "cond_or_uncond": [0]}
    with torch.no_grad():
        assert "graph replay" in call_contract(session, model, x, context, None, options, {})
        options["optimized_attention_override"] = object()
        assert "graph replay" not in str(call_contract(session, model, x, context, None, options, {}))


def test_changed_projection_helper_rejects_model(native, monkeypatch):
    model = tiny_model(native[0])
    assert model_contract(model)
    monkeypatch.setattr(native[0], "_project_group", lambda *args: NotImplemented, raising=False)
    assert not model_contract(model)


@pytest.mark.parametrize("helper", ["_prepare_gate", "_forward_native"])
def test_changed_gated_projection_contract_rejects_model(native, monkeypatch, helper):
    if not hasattr(native[0], "_prepare_gate"):
        pytest.skip("native source uses the standard projection contract")
    model = tiny_model(native[0])
    assert model_contract(model)
    owner = type(model) if helper == "_forward_native" else native[0]
    monkeypatch.setattr(owner, helper, lambda *args: NotImplemented)
    assert not model_contract(model)
