import argparse, hashlib, json, pathlib
p=argparse.ArgumentParser()
p.add_argument('source',type=pathlib.Path)
p.add_argument('output',type=pathlib.Path)
a=p.parse_args()
pins={'train':'988b8bdb93e715dde70ca249e9e2d5b91de5dbc5ed6a7abdbcc5fe1a11cf0135','valid':'7580f1942ff7893e475e031874757feff58dcce64511f2658ec5890252c8997e'}
a.output.mkdir()
system=pathlib.Path(__file__).with_name('system.txt').read_text()
for split, pin in pins.items():
    name=f'{split}.jsonl'
    src=(a.source/name).read_bytes()
    assert hashlib.sha256(src).hexdigest()==pin, name
    with (a.output/name).open('x',encoding='utf-8') as f:
        for line in src.splitlines():
            msgs=json.loads(line)['messages']
            goal=json.loads(msgs[1]['content'])
            labels={i['id'] for i in goal['snapshot']['capabilities']}
            assert labels <= set('ABCDE')
            raw=json.loads(msgs[2]['content'])['choice']
            assert raw=='abstain' or raw in labels
            msgs[0]['content']=system
            msgs[2]['content']='X' if raw=='abstain' else raw
            f.write(json.dumps({'messages':msgs},ensure_ascii=False,separators=(',',':'))+'\n')
