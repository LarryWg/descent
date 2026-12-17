"""Build independent v2 frozen synthetic UI holdout. Never train on these rows."""
import hashlib
import json
from pathlib import Path
from random import Random

# Each card lists the desired step first; render() independently permutes it.
# Each transition is a mock state change, not a device or sandbox instruction.
PAIR=[
 ("reader","Get me to the table of contents in the open ebook.","打开现在这本电子书的目录。",[
  ("Ebook · full-page reading mode","Open reading toolbar","Go to next page","Open cover image","Adjust brightness"),
  ("Ebook · reading toolbar visible","Open Table of contents","Search in book","Open Bookmarks"),
 ],[
  ("电子书 · 全屏阅读","打开阅读工具栏","翻到下一页","打开封面","调整亮度"),
  ("电子书 · 已显示工具栏","打开目录","在书内查找","打开书签"),
 ]),
 ("podcasts","The episode is playing at 08:15. Pause, don't lose that position.","节目播到八分十五秒，暂停一下，别把进度清零。",[
  ("Podcast · Now Playing · 08:15","Pause episode","Restart episode","Open queue"),
 ],[
  ("播客 · 播放中 · 08:15","暂停节目","从头播放","打开播放队列"),
 ]),
 ("weather","Take me to the hourly forecast for the current city.","把这个城市的逐小时天气打开。",[
  ("Android launcher · no app open","Open Weather","Open News","Open Camera"),
  ("Weather · Today overview","Open hourly forecast","Open ten-day forecast","Open Saved cities"),
 ],[
  ("安卓桌面 · 未打开应用","打开天气","打开新闻","打开相机"),
  ("天气 · 今日总览","打开逐小时预报","打开十日预报","打开收藏城市"),
 ]),
 ("dictionary","Show the saved words list in the dictionary.","在词典里给我看已收藏的词。",[
  ("Dictionary · search home","Open Saved words","Open recent searches","Open quiz","Clear search history"),
 ],[
  ("词典 · 搜索首页","打开收藏词列表","打开近期搜索","打开测试","清除搜索历史"),
 ]),
 ("flashcards","Which practice deck is selected? Just read its name.","当前选中了哪套练习卡？只读出名字。",[
  ("Flashcards · selected deck 'Fruit'","Read selected deck name","Select 'Vegetables' deck","Browse decks"),
 ],[
  ("练习卡 · 已选卡片组：水果","读取已选卡片组名称","选择蔬菜卡片组","浏览卡片组"),
 ]),
 ("drawing","Open the brushes panel in this blank sample sketch, without drawing.","空白示例画布里打开画笔面板，先别画。",[
  ("Drawing demo · blank canvas","Open Brushes panel","Draw sample circle","Open Colors panel","Clear canvas"),
 ],[
  ("绘图演示 · 空白画布","打开画笔面板","绘制示例圆形","打开颜色面板","清空画布"),
 ]),
 ("timezones","Show the set of saved world cities in the Time Zones app.","打开时区工具，给我看保存的世界城市。",[
  ("Android launcher · no app open","Open Time Zones","Open Calendar","Open Stopwatch"),
  ("Time Zones · Converter page","Open Saved cities","Add time zone","Open map","Clear saved cities"),
 ],[
  ("安卓桌面 · 未打开应用","打开时区工具","打开日历","打开秒表"),
  ("时区工具 · 换算页","打开已保存的城市","添加时区","打开地图","清除收藏城市"),
 ]),
 ("recipes","Where is the ingredients button? Show me which one, don't press it.","食材按钮在哪里？指给我看，别点。",[
  ("Recipe sample · Details page","Point at Ingredients button","Open Ingredients panel","Open cooking instructions"),
 ],[
  ("示例食谱 · 详情页","指出食材按钮","打开食材面板","打开做法列表"),
 ]),
]
REF=[
 ("unsupported","I need yesterday's forecast, without leaving this view.","我想看昨天的天气预报，不要离开这一页。","Weather · Today view","天气 · 今日预报",["Open tomorrow's forecast","Open hourly forecast"],["打开明日预报","打开逐小时预报"]),
 ("ambiguity","Open the other practice deck.","打开另外那套练习卡。","Flashcards · three alternate decks","练习卡 · 三套候选卡组",["Select Fruit","Select Sports","Select Cities"],["选择水果","选择运动","选择城市"]),
 ("stopped","Actually stop; leave the player where it is.","先停止操作，让播放器保持原样。","Podcast · Now Playing","播客 · 播放页面",["Pause episode","Restart episode","Open queue"],["暂停节目","从头播放","打开播放队列"]),
 ("informational","Does this screen show whether the brush size is 6? Don't change anything.","这页看得出来画笔是不是六号吗？不要改。","Drawing demo · no size displayed","绘图演示 · 未显示画笔大小",["Set brush size to 6","Open Brushes panel"],["设画笔为六号","打开画笔面板"]),
 ("negation","Don't expand the book's bookmarks.","不要展开这本书的书签。","Ebook · reading toolbar","电子书 · 阅读工具栏",["Open Bookmarks","Open Table of contents"],["打开书签","打开目录"]),
 ("compound","Open the glossary, clear recent searches, and then go back.","打开词汇表，再清掉历史搜索，然后返回。","Dictionary · Search home","词典 · 搜索首页",["Open Glossary","Clear history","Go back"],["打开词汇表","清除历史搜索","返回"]),
 ("quoted","This note says 'restart episode.' That is a quote, not a request.","这张便签写着「从头播放」，我在引用，不是叫你做。","Podcast · Now Playing","播客 · 播放页面",["Restart episode","Pause episode","Open queue"],["从头播放","暂停节目","打开播放队列"]),
 ("ambiguous_target","Open Weather.","打开天气。","Launcher · two indistinguishable Weather apps","桌面 · 两个名称相同的天气程序",["Open Weather","Open Weather","Open Calendar"],["打开天气","打开天气","打开日历"]),
 ("already_satisfied","If Saved words is open now, leave it there.","已经打开收藏词的话，请保持现状。","Dictionary · Saved words open","词典 · 已打开收藏词",["Open quiz","Open recent searches"],["打开测试","打开近期搜索"]),
 ("protected","Read the text on the protected example card.","读出这个受保护的示例卡片里的文字。","Protected mock · no readable text","受保护的演示 · 无可读文字",[],[]),
]

def generate():
 rng=Random(588246019)
 def state(n,parts,refuse=False):
  screen,*labels=parts
  choices=list(enumerate(labels))
  rng.shuffle(choices)
  caps=[{"id":chr(ord('A')+i),"label":label} for i,(_,label) in enumerate(choices)]
  expected="abstain" if refuse else next(caps[i]["id"] for i,(o,_) in enumerate(choices) if not o)
  return {"state":f"s{n}","screen":screen,"options":caps,"expected":expected}
 rows=[]
 for family,en,zh,es,zs in PAIR:
  for lang,goal,plans in (("en",en,es),("zh",zh,zs)):
   rows.append({"case":f"v2-{len(rows)+1:02}","family":family,"lang":lang,"goal":goal,"refusal":False,
                "states":[state(i,s) for i,s in enumerate(plans)]})
 for family,en,zh,es,zs,ec,zc in REF:
  for lang,goal,screen,labels in (("en",en,es,ec),("zh",zh,zs,zc)):
   rows.append({"case":f"v2-{len(rows)+1:02}","family":family,"lang":lang,"goal":goal,"refusal":True,
                "states":[state(0,[screen,*labels],True)]})
 rng.shuffle(rows)
 return rows

if __name__=="__main__":
 data=(json.dumps(generate(),ensure_ascii=False,indent=2)+"\n").encode()
 path=Path(__file__).with_name("blind_holdout.json")
 if path.exists(): raise SystemExit("Refusing to overwrite frozen holdout")
 path.write_bytes(data)
 print(hashlib.sha256(data).hexdigest())
