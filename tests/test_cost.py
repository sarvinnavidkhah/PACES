import pathlib
import pytest
from paces.network import LinkCondition,LinkEmulator
from paces.actions import Action
from paces.profiles import ProfileStore,Request,make_trace
from paces.cost import CostModel,choose_action
from paces.evaluate import run_eval,summarize
from paces.quality import gate, assert_disjoint

TOY=pathlib.Path(__file__).resolve().parents[1]/'configs/toy_PROFILE_NOT_RESULTS.json'

def test_toy_rejected_by_default():
    with pytest.raises(ValueError): ProfileStore(TOY)

def test_rtt_charged_once_per_transaction():
    x=LinkEmulator(17).transmit(1200,4,LinkCondition(10,40,0))
    assert abs(x.link_delay_ms-(40+8*1204/(10e6)*1000))<1e-7
    assert x.wire_bytes==1204

def test_negative_unsupported():
    with pytest.raises(ValueError):LinkEmulator().transmit(4,4,LinkCondition(0,0))

def test_decode_transactions_g_minus_one():
    store=ProfileStore(TOY,allow_synthetic=True)
    req=Request(0,128,32,32,100,10)
    row=store.get(Action('split',8,'fp16','fp16'),128,32)
    e=CostModel(store,seed=17).evaluate(row.action(),req)
    assert e.feasible
    assert e.bytes == row.prefill_payload_bytes+4+31*(row.decode_payload_bytes_per_token+4)
    assert e.e2e_ms==pytest.approx(e.ttft_ms+31*e.tpot_ms)
    assert e.link_ms>0

def test_quality_mask_blocks_int4():
    store=ProfileStore(TOY,allow_synthetic=True)
    actions=store.actions()
    mask=store.feasible_mask(actions,128,32)
    assert not mask[actions.index(Action('split',8,'int4','int4'))]

def test_no_future_output_leakage():
    store=ProfileStore(TOY,allow_synthetic=True)
    req1=Request(0,128,32,32,50,40)
    req2=Request(0,128,32,128,50,40)
    actions=store.actions()
    cost=CostModel(store)
    # Action selection uses the same known predicted length; actual length has
    # no effect on decision. Actual-outcome cost requires its own measured bucket.
    assert choose_action('joint_greedy',cost,req1,actions)==choose_action('joint_greedy',cost,req2,actions)
    assert cost.evaluate(Action("cloud"),req2).feasible
    assert not cost.evaluate(Action("cloud"),req2,realized=True).feasible

def test_toy_results_flagged():
    store=ProfileStore(TOY,allow_synthetic=True)
    df=run_eval(store,make_trace(n=4),method='joint_greedy')
    assert all(df.metric_provenance=='SYNTHETIC_TOY_NOT_FOR_PAPER')
    assert all(df.network_kind=='APPLICATION_LEVEL_EMULATION')
    assert summarize(df)['requests']==4

def test_quality_gate_and_leakage():
    assert gate(5.0,5.05,{'boolq':.9},{'boolq':.895})['accepted']
    assert not gate(5.0,5.5,{'boolq':.9},{'boolq':.895})['accepted']
    with pytest.raises(AssertionError):assert_disjoint([1,2],[2,3],[4])
