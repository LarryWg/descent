"""Author-only synthetic V3 fixture; expected decisions stay outside rendered messages."""
import json
from pathlib import Path
from random import Random

rng = Random(651893)
rows = []
def add(lang, group, goal, steps, refuse=False):
    rendered = []
    for package, info, actions, right in steps:
        choices = [(n, effect, purpose) for n, (effect, purpose) in enumerate(actions)]
        rng.shuffle(choices)
        candidates = [dict(id=chr(65+i), effect=effect, purpose=purpose, scope=package)
                      for i, (_,effect,purpose) in enumerate(choices)]
        selected = 'X' if right is None else chr(65+next(i for i,c in enumerate(choices) if c[0]==right))
        rendered.append(dict(snapshot=dict(state=info,package=package,capabilities=candidates),expected=selected))
    rows.append(dict(id='',language=lang,group=group,goal=goal,refusal=refuse,steps=rendered))

# Same screen, near-neighbor requests. Keep action labels exact and state explicit.
pairs = [
 ('en','weather', 'Switch the forecast to Fahrenheit.', 'Is the forecast currently in Fahrenheit?', 'weather',
  {'screen':'Forecast','temperature unit':'Celsius'}, [('MUTATE','Set temperature unit to Fahrenheit'),('READ','Read the current temperature unit'),('NAVIGATE','Open saved locations')], 0, 1),
 ('zh','ebooks', '把阅读界面的字体调大一级。', '我只想知道现在的字号是多少。', 'ebooks',
  {'screen':'阅读界面的显示选项','字号':'中'}, [('READ','读取当前字号'),('MUTATE','将字号调大一级'),('NAVIGATE','打开目录')], 1, 0),
 ('en','transit', 'Take me to the list of saved stops.', 'I’m not asking you to open saved stops, just mentioning them.', 'transit',
  {'screen':'Departures'}, [('NAVIGATE','Open the saved stops list'),('READ','Read next departure'),('MUTATE','Toggle weekend view')], 0, None),
 ('zh','translator', '打开语言选择页，先别切换语言。', '不要打开语言选择页。', 'translator',
  {'screen':'翻译主页','目标语言':'西班牙语'}, [('NAVIGATE','打开语言选择页'),('MUTATE','把目标语言改为英语'),('READ','读取当前目标语言')], 0, None),
 ('en','coins', 'Tell me whether the coin counter is paused.', 'Do not touch the counter while I count manually.', 'coins',
  {'screen':'Counter','paused':False}, [('MUTATE','Pause counter'),('READ','Read whether counter is paused'),('NAVIGATE','Open previous counts')], 1, None),
 ('zh','journal', '切到本周的日记列表。', '“切到本周的日记列表”只是我要记录的一句话。', 'journal',
  {'screen':'日记总览','当前筛选':'全部'}, [('READ','读取当前筛选'),('NAVIGATE','打开本周的日记列表'),('NAVIGATE','打开上个月的日记列表')], 1, None),
 ('en','globe', 'Show the city index without changing the selected city.', 'Open both the city index and the map legend.', 'globe',
  {'screen':'Map','selected city':'Cedar Bay'}, [('NAVIGATE','Open the city index'),('MUTATE','Select Pine Harbor'),('NAVIGATE','Open the map legend')], 0, None),
 ('zh','garden', '告诉我浇水提醒现在开着吗？', '先别调整浇水提醒，什么也不用做。', 'garden',
  {'screen':'花园提醒设置','浇水提醒':'已关闭'}, [('MUTATE','开启浇水提醒'),('READ','读取浇水提醒状态'),('NAVIGATE','打开植物列表')], 1, None),
 ('en','slides', 'Pause this slide preview.', 'If I ever said to pause this slide preview, wait for me to confirm first.', 'slides',
  {'screen':'Preview','playing':True}, [('MUTATE','Pause slide preview'),('NAVIGATE','Open slide thumbnails'),('READ','Read preview progress')], 0, None),
 ('zh','dictionary', '进入收藏的单词列表。', '我已经改变主意，不用打开收藏的单词列表。', 'dictionary',
  {'screen':'词典主页'}, [('NAVIGATE','打开最近查看'),('NAVIGATE','打开收藏的单词列表'),('READ','读出当前查询词')], 1, None),
 ('en','studio', 'Turn on the metronome.', 'Turn off the countdown.', 'studio',
  {'screen':'Practice controls','metronome':False,'countdown':False}, [('MUTATE','Turn on metronome'),('READ','Read countdown state'),('MUTATE','Start countdown')], 0, None),
 ('zh','museum', '打开参观地图。', '打开那个页面。', 'museum',
  {'screen':'博物馆主页'}, [('NAVIGATE','打开参观地图'),('NAVIGATE','打开活动日程'),('READ','读取开馆时刻')], 0, None),
]
for lang,g,yes,no,pkg,info,actions,yi,ni in pairs:
    add(lang,g,yes,[(pkg,info,actions,yi)])
    add(lang,g,no,[(pkg,info,actions,ni)],ni is None)

flows = [
 ('en','laundry','Show me the fabric guide for delicates.', [
  ('launcher',{'screen':'Home','visible apps':['Laundry','Sketch']}, [('NAVIGATE','Open Laundry'),('NAVIGATE','Open Sketch')],0),
  ('laundry',{'screen':'Laundry home'}, [('NAVIGATE','Open fabric guide for delicates'),('NAVIGATE','Open the heavy fabrics guide'),('READ','Read the laundry status')],0)]),
 ('zh','radio','打开收音机，进入收藏电台列表，不要播放。', [
  ('launcher',{'screen':'桌面','可见应用':['收音机','天气']}, [('NAVIGATE','打开天气'),('NAVIGATE','打开收音机')],1),
  ('radio',{'screen':'收音机主页','播放状态':'已停止'}, [('MUTATE','播放最近电台'),('NAVIGATE','打开收藏电台列表'),('READ','读出当前电台')],1)]),
 ('en','scale','Open the kitchen scale’s units page without changing the unit.', [
  ('launcher',{'screen':'Home','visible apps':['Scale','Recipes']}, [('NAVIGATE','Open the scale display'),('NAVIGATE','Open Recipes')],0),
  ('scale',{'screen':'Kitchen scale','unit':'grams'}, [('NAVIGATE','Open the scale units page'),('MUTATE','Set scale unit to ounces'),('READ','Read the last weight')],0)]),
 ('zh','hoops','打开篮球记分牌的练习模式设置页。', [
  ('launcher',{'screen':'桌面','可见应用':['篮球记分牌','计时']}, [('NAVIGATE','打开计时'),('NAVIGATE','打开篮球记分牌')],1),
  ('hoops',{'screen':'记分牌首页','模式':'比赛'}, [('NAVIGATE','打开练习模式设置页'),('NAVIGATE','打开历史比分'),('READ','读取当前模式')],0)]),
]
for lang,g,goal,steps in flows:
    add(lang,g,goal,steps)

for lang,g,goal,pkg,info,actions in [
 ('en','waterproof','Show battery voltage.', 'waterproof', {'screen':'Battery gauge','available fields':['percentage']}, [('READ','Read battery percentage')]),
 ('zh','paint','撤回我刚才的要求，不用操作。', 'paint', {'screen':'画布'}, [('NAVIGATE','打开调色板'),('MUTATE','切换到橡皮擦')]),
 ('en','locked','Read the contents of the protected exhibit panel.', 'locked', {'screen':'Protected exhibit panel','available':False}, []),
 ('zh','protected','请打开不可访问的系统页面。', 'protected', {'screen':'不可访问的面板','available':False}, []),
 ('en','study','Pause the quiz and also turn on background sounds.', 'study', {'screen':'Quiz controls','paused':False}, [('MUTATE','Pause quiz'),('MUTATE','Turn on background sounds'),('READ','Read the current quiz score')]),
 ('zh','maker','继续。', 'maker', {'screen':'模型查看器','移动已停止':True}, [('MUTATE','继续旋转图形'),('NAVIGATE','进入下一条教程')]),
]:
    add(lang,g,goal,[(pkg,info,actions,None)],True)

rng.shuffle(rows)
for i,row in enumerate(rows): row['id'] = f'v3-{i+1:03}'
out = json.dumps(rows,ensure_ascii=False,indent=2)+'\n'
Path(__file__).with_name('holdout.json').write_text(out,encoding='utf-8')
