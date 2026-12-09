"""Small real API smoke check; prints results, never credentials."""
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.chatbot import ask, warm_up

print('Warm-up seconds:', round(warm_up(), 2), flush=True)
history=[]
for q in ['What is a spring in the Wyckoff method?', 'Where should I place a stop after one?',
          'Backtest META for 2025', 'What is the best pizza in Boston?']:
    result = ask(q, history=history if 'after one' in q else None, log=False)
    print(q, '->', result['mode'], '|', result['answer'][:180], flush=True)
    assert result['answer'].strip()
    assert result['mode'] != 'fallback', 'Live answer service was unavailable'
    if q.startswith('Backtest'): assert result['mode']=='stock'
    if 'pizza' in q: assert result['mode']=='off_topic'
    history += [{'role':'user','content':q},{'role':'assistant','content':result['answer']}]
print('LIVE CHAT SMOKE PASSED', flush=True)
