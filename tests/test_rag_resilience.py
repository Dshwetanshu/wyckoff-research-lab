import pytest
import rag.graph as module
from rag.chatbot import ask


def fail(*args,**kwargs):
    raise RuntimeError('Simulated service outage')


def pair(score):
    return {'id':0,'question':'example','answer':'Relevant excerpt','label':'Personal Life',
            'score':score,'vector_score':.7}


def test_no_weak_excerpt_on_api_failure(monkeypatch):
    monkeypatch.setattr(module,'get_helper_llm',fail)
    monkeypatch.setattr(module,'retrieve',lambda *a,**k:[pair(.001)])
    monkeypatch.setattr(module,'vector_retrieve',lambda *a,**k:[{'score':.3}])
    state=module.build_graph().invoke({'question':'unrelated','history':[],'log':False})
    assert state['mode']=='fallback' and state['sources']==[]
    assert 'Relevant excerpt' not in state['answer']


def test_strong_excerpt_remains_available_on_api_failure(monkeypatch):
    monkeypatch.setattr(module,'get_helper_llm',fail)
    monkeypatch.setattr(module,'retrieve',lambda *a,**k:[pair(.9)])
    monkeypatch.setattr(module,'vector_retrieve',lambda *a,**k:[{'score':.7}])
    state=module.build_graph().invoke({'question':'relevant','history':[],'log':False})
    assert state['mode']=='fallback' and 'Relevant excerpt' in state['answer']


def test_retrieval_failure_is_user_visible_not_crash(monkeypatch):
    monkeypatch.setattr(module,'get_helper_llm',fail)
    monkeypatch.setattr(module,'retrieve',fail)
    state=module.build_graph().invoke({'question':'question','history':[],'log':False})
    assert state['mode']=='fallback' and state['sources']==[]


def test_public_interface_rejects_invalid_inputs():
    with pytest.raises(ValueError): ask('   ')
    with pytest.raises(ValueError): ask('x'*4001)
