"""Bounded coordination between public ASR events and voice reply submission."""

from __future__ import annotations

import asyncio
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from typing import Callable


MAX_FOLLOW_UP_TRANSCRIPTS = 3
FIRST_FOLLOW_UP_TIMEOUT_SECONDS = 8.0
IDLE_TIMEOUT_SECONDS = 6.0
TOTAL_TIMEOUT_SECONDS = 18.0
VOICE_REQUEST_TTL_SECONDS = 30.0
MAX_COMBINED_TEXT_CHARS = 2000
ROOM_MISMATCH_WARNING_SECONDS = 30.0
MAX_DEDUPLICATION_IDS = 512

# Lightweight built-in Mandarin syllable table (no external dependencies)
# covering high-frequency characters, streamer/bot nicknames, and common ASR homophones.
_PINYIN_GROUPS: dict[str, str] = {
    "a": "阿啊吖呵腌",
    "ai": "爱愛哀挨埃唉艾矮蔼隘碍礙",
    "an": "安按暗岸案俺庵鞍氨胺",
    "ang": "昂肮盎",
    "ao": "奥奧傲熬凹敖袄澳懊",
    "ba": "八巴吧把爸霸拔罢罷坝芭疤靶叭",
    "bai": "白百拜败敗摆擺柏伯掰",
    "ban": "半办辦班般板版伴扮搬斑颁瓣扳",
    "bang": "帮幫棒旁榜绑綁镑磅膀",
    "bao": "宝寶包保报報抱爆薄暴饱飽剥胞堡雹",
    "bei": "北被背备備杯贝貝辈悲倍卑碑焙",
    "ben": "本奔笨苯",
    "beng": "崩蹦泵绷甭",
    "bi": "比必笔筆闭閉币幣避壁鼻毕畢逼彼碧蔽臂秘",
    "bian": "变變边邊便编編遍辨辩辯贬扁鞭",
    "biao": "表标標飙彪镖裱",
    "bie": "别別憋鳖",
    "bin": "宾賓滨濱频斌彬濒",
    "bing": "冰兵并並病饼餅柄秉禀",
    "bo": "波播博伯脖泊驳剥菠玻勃搏簿",
    "bu": "不步部布补補捕怖哺埠卜",
    "ca": "擦拆嚓",
    "cai": "才彩采菜猜财財裁材踩蔡",
    "can": "参參餐残殘惨慘灿燦蚕",
    "cang": "藏苍蒼仓倉沧舱",
    "cao": "草操曹槽糙",
    "ce": "测測策侧側册冊厕",
    "cen": "参岑",
    "ceng": "曾层層蹭",
    "cha": "查差茶察插叉叉刹岔茶碴",
    "chai": "拆柴差钗",
    "chan": "产產单禅禪缠纏馋颤铲阐蝉",
    "chang": "长長常场場唱厂廠尝嘗肠暢畅昌倡敞偿",
    "chao": "超朝潮炒吵抄巢嘲钞",
    "che": "车車彻徹撤扯澈",
    "chen": "陈陳沉晨尘塵臣称趁衬橙辰",
    "cheng": "成城程称稱乘承诚誠撑盛橙呈惩澄秤",
    "chi": "吃持池迟遲尺齿齒赤翅痴耻斥驰匙",
    "chong": "冲沖充重虫蟲崇宠寵",
    "chou": "抽愁臭丑醜仇筹酬稠绸",
    "chu": "出初除处處楚触觸储廚厨畜础雏",
    "chua": "欻",
    "chuai": "揣踹",
    "chuan": "传傳穿船川串喘",
    "chuang": "创創窗床闯闖疮",
    "chui": "吹垂锤炊捶",
    "chun": "春纯純唇醇蠢椿",
    "chuo": "戳绰辍",
    "ci": "次此词詞辞辭刺瓷慈磁赐雌伺",
    "cong": "从從聪聰葱丛叢匆",
    "cou": "凑湊",
    "cu": "粗促醋簇卒",
    "cuan": "窜篡攒",
    "cui": "催脆翠粹摧崔萃",
    "cun": "村存寸蹲",
    "cuo": "错錯措搓撮挫",
    "da": "大打达達答搭哒嗒",
    "dai": "代带帶待袋戴呆贷逮歹怠",
    "dan": "但单單蛋淡担擔弹彈旦胆膽诞丹氮",
    "dang": "当當党黨档檔挡擋荡蕩",
    "dao": "到道导導刀倒岛島盗稻悼捣祷",
    "de": "的得德地底",
    "dei": "得",
    "deng": "等登灯燈邓凳瞪澄",
    "di": "地第低底的帝弟敌敵递遞滴迪抵蒂堤笛缔",
    "dia": "嗲",
    "dian": "点點电電店典垫墊殿颠癫淀碘掂",
    "diao": "掉调調吊雕钓釣叼刁",
    "die": "跌蝶叠疊爹碟谍",
    "ding": "定顶頂订訂丁盯钉鼎叮",
    "diu": "丢丟",
    "dong": "东東动動冬懂洞董冻凍栋咚",
    "dou": "都斗鬥豆抖兜陡逗窦",
    "du": "度读讀独獨都毒渡赌賭堵肚杜督镀",
    "duan": "段短断斷端锻缎",
    "dui": "对對队隊堆兑兌",
    "dun": "顿頓盾蹲吨炖钝囤",
    "duo": "多度朵躲夺奪堕舵哆剁",
    "e": "饿餓恶惡额額鹅鵝俄哦阿厄遏扼愕",
    "ei": "诶欸",
    "en": "恩嗯摁",
    "er": "二而儿兒耳尔爾饵贰",
    "fa": "发發法罚罰乏伐阀",
    "fan": "反翻饭飯范範犯烦煩凡繁返泛帆番贩",
    "fang": "方放房防访訪仿芳纺妨坊",
    "fei": "非飞飛费費肥废廢肺菲啡匪沸",
    "fen": "分份粉纷紛奋奮愤憤芬氛焚坟",
    "feng": "风風封丰豐峰锋鋒逢凤鳳奉疯瘋缝讽",
    "fo": "佛",
    "fou": "否缶",
    "fu": "服福付副富复復父夫府负負符浮扶妇婦附幅覆腐抚辅肤赋敷弗",
    "ga": "嘎尬咖伽",
    "gai": "改该該概盖蓋钙丐",
    "gan": "感干乾幹敢赶趕甘肝杆尴柑竿",
    "gang": "刚剛钢鋼港岗崗纲缸杠",
    "gao": "高告搞稿糕膏皋镐",
    "ge": "个個歌哥格各革割隔阁閣鸽胳疙蛤戈",
    "gei": "给給",
    "gen": "跟根亘艮",
    "geng": "更耕梗耿颈庚羹",
    "gong": "工公功共供攻宫宮贡貢弓恭巩躬",
    "gou": "够夠购購狗构構勾沟溝苟钩",
    "gu": "古故股顾顧固估鼓谷骨孤姑雇菇辜蛊",
    "gua": "挂掛瓜刮寡卦",
    "guai": "怪乖拐",
    "guan": "关關管官观觀馆館惯慣冠贯灌罐",
    "guang": "光广廣逛",
    "gui": "贵貴规規归歸鬼桂柜櫃轨軌龟龜跪",
    "gun": "滚滾棍",
    "guo": "国國过過果锅鍋郭裹",
    "ha": "哈蛤",
    "hai": "还還海害孩骇亥咳嗨",
    "han": "汉漢含寒喊汗韩韓旱罕涵焊憨悍",
    "hang": "行航杭巷夯",
    "hao": "好号號毫豪耗浩郝皓嚎",
    "he": "和合河何核喝贺賀荷盒赫鹤禾",
    "hei": "黑嘿",
    "hen": "很恨狠痕",
    "heng": "横橫恒恆衡哼亨",
    "hong": "红紅宏洪轰轟虹鸿鴻哄烘",
    "hou": "后後候厚猴喉吼侯",
    "hu": "护護互户戶呼湖虎胡乎忽狐糊壶弧琥",
    "hua": "话話化花画畫华華划劃滑哗",
    "huai": "坏壞怀懷淮徊槐",
    "huan": "换換欢歡环環还還缓緩唤患幻焕痪",
    "huang": "黄黃皇慌荒晃谎煌凰惶簧",
    "hui": "会會回挥揮灰汇匯辉輝毁毀惠慧悔绘繪恢徽",
    "hun": "混婚魂昏浑荤",
    "huo": "活火或货貨获獲伙夥祸禍豁霍",
    "ji": "机機及极極级級几幾己记記纪紀技际際既基济濟击擊积積集激鸡雞奇计計季寄寂吉急疾剂挤迹肌姬",
    "jia": "家加价價假架甲佳驾駕夹夾嘉嫁贾颊茄",
    "jian": "见見间間建件简簡健监監坚堅减減检檢剑劍渐漸尖肩兼践鉴剪箭荐舰艰",
    "jiang": "酱醬讲講江将將降奖獎姜僵匠疆浆桨蒋",
    "jiao": "叫教交较較角脚腳觉覺焦胶膠骄驕娇狡浇搅缴轿饺酵",
    "jie": "接节節界解结結姐借戒街介阶階杰傑捷截竭揭皆洁潔",
    "jin": "进進今金近紧緊仅僅尽盡禁津劲勁斤巾锦谨晋浸筋",
    "jing": "经經精京静靜境镜鏡景警净淨竟竞競敬惊驚晶井径茎鲸",
    "jiong": "窘炯",
    "jiu": "就九久旧舊酒究救纠糾舅揪疚",
    "ju": "局具据據举舉句剧劇巨聚居拒距俱菊橘驹鞠",
    "juan": "卷捐圈倦绢眷",
    "jue": "决決觉覺绝絕掘爵倔诀",
    "jun": "军軍均君俊菌峻骏",
    "ka": "卡咖喀咔",
    "kai": "开開凯凱慨楷揩",
    "kan": "看刊砍堪勘坎侃",
    "kang": "康抗扛慷炕",
    "kao": "考靠烤拷",
    "ke": "可客科课課克刻颗顆壳殼渴咳坷苛棵磕",
    "ken": "肯恳垦啃",
    "keng": "坑铿",
    "kong": "空控恐孔",
    "kou": "口扣抠寇",
    "ku": "苦哭库庫酷裤褲枯窟",
    "kua": "夸誇跨垮胯",
    "kuai": "快块塊会筷",
    "kuan": "宽寬款",
    "kuang": "况況框狂矿礦旷眶",
    "kui": "亏虧愧溃魁窥葵馈",
    "kun": "困昆坤捆",
    "kuo": "扩擴阔闊括",
    "la": "拉啦辣垃腊蜡喇",
    "lai": "来來赖賴莱",
    "lan": "蓝藍兰蘭览覽栏欄懒懶烂爛拦篮缆澜",
    "lang": "浪狼朗郎廊榔",
    "lao": "老劳勞牢捞烙佬姥酪",
    "le": "了乐樂勒肋",
    "lei": "类類累雷泪淚垒蕾肋",
    "leng": "冷愣棱",
    "li": "里裏裡理力立利离離历歷例丽麗礼禮李粒励勵莉梨璃厘黎狸栗俐厉",
    "lia": "俩倆",
    "lian": "连連联聯练練脸臉恋戀链鏈莲蓮廉怜敛",
    "liang": "两兩量亮良凉涼粮糧梁辆輛谅",
    "liao": "了料聊疗療辽遼寥撩",
    "lie": "列烈裂劣猎獵",
    "lin": "林临臨邻鄰淋琳磷麟凛",
    "ling": "灵靈领領令零另龄齡铃鈴凌岭菱伶",
    "liu": "流留六刘劉柳溜硫榴",
    "long": "龙龍隆笼籠拢聋胧",
    "lou": "楼樓露漏陋搂",
    "lu": "路录錄陆陸露炉爐鲁鹿卢芦禄颅",
    "luan": "乱亂卵峦",
    "lue": "略掠",
    "lun": "论論轮輪伦倫仑",
    "luo": "落罗羅洛络絡萝蘿螺裸锣",
    "lv": "绿綠率旅律虑慮履驴铝",
    "ma": "吗嗎妈媽马馬码碼麻骂罵嘛玛",
    "mai": "买買卖賣麦麥脉脈迈埋",
    "man": "满滿慢漫曼蛮蔓瞒馒",
    "mang": "忙盲茫芒莽",
    "mao": "猫貓毛冒贸貿帽貌矛茂茅锚",
    "me": "么麼嘛",
    "mei": "没沒美每妹眉梅媒煤枚魅霉玫",
    "men": "们們门門闷悶",
    "meng": "梦夢萌猛盟蒙孟檬",
    "mi": "米密迷秘蜜谜謎弥觅咪眯",
    "mian": "面免棉眠绵勉缅",
    "miao": "秒苗妙描庙廟喵渺",
    "mie": "灭滅蔑",
    "min": "民敏敏悯抿皿闽",
    "ming": "明名命鸣鳴铭冥茗",
    "miu": "谬",
    "mo": "模魔莫默末磨摸墨膜陌摩抹蘑寞",
    "mou": "某谋謀眸",
    "mu": "目木母幕牧募墓慕穆姆",
    "na": "那拿哪纳納呐娜钠",
    "nai": "奶耐乃奈奈萘",
    "nan": "难難南男楠",
    "nang": "囊",
    "nao": "脑腦闹鬧恼惱挠",
    "ne": "呢呐哪",
    "nei": "内內哪",
    "nen": "嫩",
    "neng": "能",
    "ni": "你尼泥拟擬逆妮腻匿霓",
    "nian": "年念粘黏碾拈廿",
    "niang": "娘酿釀",
    "niao": "鸟鳥尿袅",
    "nie": "捏涅聂孽",
    "nin": "您",
    "ning": "宁寧凝拧柠",
    "niu": "牛扭纽钮拗",
    "nong": "农農弄浓濃",
    "nu": "努怒奴",
    "nuan": "暖",
    "nue": "虐疟",
    "nuo": "诺諾挪糯",
    "nv": "女",
    "o": "哦喔噢",
    "ou": "欧歐偶呕藕鸥",
    "pa": "怕爬趴帕扒啪葩",
    "pai": "拍排派牌徘",
    "pan": "判盘盤盼攀叛潘畔",
    "pang": "旁胖庞膀",
    "pao": "跑炮泡抛袍咆",
    "pei": "配陪培佩赔賠胚沛",
    "pen": "喷噴盆",
    "peng": "朋碰彭棚膨捧烹鹏",
    "pi": "皮屁批匹脾疲啤劈辟坯僻琵",
    "pian": "片篇偏骗騙便翩",
    "piao": "票飘飄漂瓢",
    "pie": "撇瞥",
    "pin": "品拼贫貧频頻聘",
    "ping": "平评評屏瓶凭憑苹蘋坪",
    "po": "破迫坡泼颇婆魄泊",
    "pou": "剖",
    "pu": "普铺鋪扑撲朴樸谱譜葡瀑",
    "qi": "起其期气氣七企器奇齐齊启啟妻骑騎旗弃棄欺漆棋祈崎凄戚",
    "qia": "恰洽掐卡",
    "qian": "前千钱錢签簽浅淺欠迁遷牵牽潜潛谦歉铅遣",
    "qiang": "强強抢搶墙牆枪槍腔呛",
    "qiao": "桥橋巧敲悄瞧乔翘侨俏壳",
    "qie": "切且窃怯茄",
    "qin": "亲親勤琴侵秦禽芹沁",
    "qing": "请請情清轻輕青倾傾庆慶晴卿氢",
    "qiong": "穷窮琼",
    "qiu": "求球秋丘囚酋",
    "qu": "去区區取趣曲驱驅趋趨渠屈躯",
    "quan": "全权權圈劝勸泉拳券犬",
    "que": "却卻确確缺雀鹊",
    "qun": "群裙",
    "ran": "然燃染冉",
    "rang": "让讓嚷壤",
    "rao": "绕繞扰擾饶",
    "re": "热熱惹",
    "ren": "人认認任忍仁刃韧",
    "reng": "仍扔",
    "ri": "日",
    "rong": "容融荣榮绒溶熔榕",
    "rou": "肉柔揉",
    "ru": "如入乳儒辱茹汝",
    "ruan": "软軟阮",
    "rui": "瑞锐銳蕊",
    "run": "润潤闰",
    "ruo": "若弱",
    "sa": "撒洒灑萨薩",
    "sai": "赛賽塞腮",
    "san": "三散伞傘",
    "sang": "桑丧喪嗓",
    "sao": "扫掃骚嫂",
    "se": "色涩瑟塞",
    "sen": "森",
    "seng": "僧",
    "sha": "杀殺沙傻纱啥刹煞",
    "shai": "晒曬筛",
    "shan": "山善闪閃衫删扇陕擅膳珊",
    "shang": "上商伤傷赏賞尚尚裳",
    "shao": "少烧燒稍绍紹哨勺芍",
    "she": "社设設射涉摄攝舍蛇舌奢",
    "shen": "什身深神审審申伸甚慎渗肾参",
    "sheng": "生声聲省胜勝升圣聖盛剩绳",
    "shi": "是时時事十实實使世市师師式试試识識视視室势勢始示史石食失施湿詩诗氏拾矢誓狮",
    "shou": "手收受首守售瘦寿壽兽獸授",
    "shu": "书書数數属屬术術树樹输輸熟叔疏舒殊鼠蔬署竖束",
    "shua": "刷耍",
    "shuai": "帅帥衰甩摔",
    "shuan": "栓拴",
    "shuang": "双雙爽霜",
    "shui": "水睡谁誰税稅",
    "shun": "顺順瞬",
    "shuo": "说說硕烁朔",
    "si": "四思死司私丝絲似寺饲撕肆斯嘶",
    "song": "送松宋颂诵耸",
    "sou": "搜艘嗽",
    "su": "素速诉訴俗苏蘇宿肃塑酥粟",
    "suan": "算酸蒜",
    "sui": "岁歲随隨碎虽雖穗隧",
    "sun": "损損孙孫笋",
    "suo": "所缩縮锁鎖索嗦梭",
    "ta": "他她它塔踏塌拓",
    "tai": "台臺太态態抬泰胎苔",
    "tan": "谈談探叹嘆弹彈坦贪摊坛碳毯炭",
    "tang": "糖堂汤湯躺唐趟烫塘棠",
    "tao": "套讨討逃桃陶淘涛萄掏",
    "te": "特忑",
    "teng": "疼腾騰藤",
    "ti": "提体體题題替梯踢剔啼屉",
    "tian": "天田甜添填舔",
    "tiao": "条條跳调調挑眺",
    "tie": "铁鐵贴貼帖",
    "ting": "听聽停庭厅廳挺艇亭婷",
    "tong": "同通统統痛童铜銅桶筒桐瞳",
    "tou": "头頭投透偷",
    "tu": "图圖土突途涂塗吐兔徒屠秃",
    "tuan": "团團湍",
    "tui": "推退腿颓褪",
    "tun": "吞屯臀",
    "tuo": "脱拖托妥拓驼椭",
    "wa": "挖瓦娃哇蛙袜",
    "wai": "外歪",
    "wan": "完万萬晚玩湾灣碗弯彎丸顽挽婉宛腕",
    "wang": "王网網望往忘旺汪亡妄枉",
    "wei": "为為位未维維委卫衛微围圍尾味威危唯伟偉违違慰喂伪畏胃苇",
    "wen": "文问問稳穩温溫闻聞吻纹蚊",
    "weng": "翁嗡",
    "wo": "我握窝窩卧沃喔",
    "wu": "无無五物务務武舞午屋误誤伍污悟雾霧乌烏吴巫吾捂",
    "xi": "西系希息喜习習细細戏戲洗吸席析夕惜溪昔锡稀袭膝悉媳曦汐",
    "xia": "下夏吓嚇峡狭霞瞎虾蝦暇",
    "xian": "先现現线線显顯限县縣险險鲜鮮仙贤闲弦咸衔宪献嫌陷纤",
    "xiang": "想向像象项項相香响響乡鄉享详詳箱降祥翔橡",
    "xiao": "小笑效校消销銷晓曉肖萧宵哮嚣",
    "xie": "些写寫谢謝謝协協鞋斜血携谐泄卸屑邪械歇蟹",
    "xin": "心新信辛欣薪芯锌馨",
    "xing": "行性星兴興形型醒姓幸刑杏腥",
    "xiong": "雄兄胸熊凶汹",
    "xiu": "修休秀袖绣锈羞嗅",
    "xu": "需许許续續须須序虚虛叙蓄徐绪",
    "xuan": "选選宣旋悬玄轩炫喧",
    "xue": "学學雪血削穴靴",
    "xun": "寻尋训訓讯訊迅循询巡熏旬",
    "ya": "压壓亚亞牙呀鸭鴨押雅芽崖哑鸦",
    "yan": "研言眼演验驗严嚴沿烟煙盐鹽颜顏延炎岩宴艳燕咽掩厌彦砚",
    "yang": "样樣阳陽养養央扬揚洋羊氧仰痒",
    "yao": "要药藥摇搖腰邀遥耀咬妖姚窑谣",
    "ye": "也业業夜爷爺叶葉页頁野液冶耶椰",
    "yi": "一以已意议議义義易医醫亿億益艺藝异異移依宜遗遺衣仪儀疑伊译譯乙亦亿抑忆翼逸椅蚁",
    "yin": "因音引印银銀饮飲阴陰隐隱吟姻瘾",
    "ying": "应應影营營英迎硬映赢贏盈婴鹰樱莹",
    "yo": "哟呦",
    "yong": "用永拥擁勇泳咏佣庸踊",
    "you": "有又由游友优優油邮郵右幼犹忧幽悠诱佑柚",
    "yu": "于於与與语語育遇预預余域鱼魚雨玉宇羽欲狱愈娱御渔愉郁喻裕吁",
    "yuan": "元原员員院远遠愿願圆圓园園源缘緣援冤袁",
    "yue": "月约約越乐樂阅閱跃躍岳粤",
    "yun": "运運云雲允韵韻匀孕蕴晕",
    "za": "杂雜砸咋扎",
    "zai": "在再载載灾災栽仔宰",
    "zan": "赞贊暂暫咱攒",
    "zang": "藏脏髒葬赃",
    "zao": "早造遭糟燥澡灶噪枣皂",
    "ze": "则則责責择擇泽澤咋",
    "zei": "贼賊",
    "zen": "怎",
    "zeng": "增曾赠贈憎",
    "zha": "扎炸查诈渣闸眨榨",
    "zhai": "摘债債窄宅斋寨",
    "zhan": "展战戰站占粘斩盏绽湛",
    "zhang": "张張长長章掌涨漲账帳障丈仗彰",
    "zhao": "找照招赵趙着召兆罩爪朝",
    "zhe": "这這着者折哲遮蔗",
    "zhen": "真针針阵陣镇鎮振震珍诊侦枕贞",
    "zheng": "正政证證整争爭征郑症挣蒸睁",
    "zhi": "之只知制直治指质質至志职職支织織值止执執智纸紙置枝脂肢址滞",
    "zhong": "中种種重众衆终終钟鐘忠肿仲",
    "zhou": "周州洲舟轴昼粥皱咒",
    "zhu": "主住注助著筑築猪豬珠竹祝柱逐煮驻嘱",
    "zhua": "抓爪",
    "zhuai": "拽",
    "zhuan": "专專转轉传傳赚賺砖撰",
    "zhuang": "装裝状狀壮壯撞庄莊桩",
    "zhui": "追坠缀锥",
    "zhun": "准準",
    "zhuo": "桌捉着卓琢酌浊",
    "zi": "子自字资資紫仔姿咨滋籽姊",
    "zong": "总總宗综綜踪棕纵",
    "zou": "走奏揍邹",
    "zu": "组組足族祖阻租卒",
    "zuan": "钻鑽",
    "zui": "最嘴罪醉",
    "zun": "尊遵",
    "zuo": "做作坐座左昨佐",
}


def _build_char_to_pinyins() -> dict[str, tuple[str, ...]]:
    mapping: dict[str, list[str]] = {}
    for syllable, chars in _PINYIN_GROUPS.items():
        for ch in chars:
            readings = mapping.setdefault(ch, [])
            if syllable not in readings:
                readings.append(syllable)
    return {ch: tuple(readings) for ch, readings in mapping.items()}


_CHAR_TO_PINYINS: dict[str, tuple[str, ...]] = _build_char_to_pinyins()

_INITIALS = (
    "zh",
    "ch",
    "sh",
    "b",
    "p",
    "m",
    "f",
    "d",
    "t",
    "n",
    "l",
    "g",
    "k",
    "h",
    "j",
    "q",
    "x",
    "r",
    "z",
    "c",
    "s",
    "y",
    "w",
)

_NEAR_INITIAL_PAIRS = frozenset(
    {
        frozenset(("b", "p")),
        frozenset(("d", "t")),
        frozenset(("g", "k")),
        frozenset(("n", "l")),
        frozenset(("f", "h")),
        frozenset(("r", "l")),
        frozenset(("z", "zh")),
        frozenset(("c", "ch")),
        frozenset(("s", "sh")),
        frozenset(("j", "q")),
        frozenset(("q", "x")),
        frozenset(("z", "c")),
        frozenset(("zh", "ch")),
    }
)

_NEAR_FINAL_PAIRS = frozenset(
    {
        frozenset(("an", "ang")),
        frozenset(("ian", "iang")),
        frozenset(("uan", "uang")),
        frozenset(("en", "eng")),
        frozenset(("in", "ing")),
        frozenset(("un", "ong")),
        frozenset(("o", "uo")),
        frozenset(("u", "v")),
    }
)

_FUZZY_STRIP_PUNCTUATION = frozenset(
    "，。！？、,.!?;；:：—–-~～·•()（）[]【】\"'“”‘’"
)


@dataclass(frozen=True)
class VoiceReplyRequest:
    room_id: int
    session_generation: str
    transcript_ids: tuple[int | str, ...]
    texts: tuple[str, ...]
    created_monotonic: float
    expires_monotonic: float


@dataclass(frozen=True)
class VoiceDialogueRuntime:
    enabled: bool
    trigger_names: tuple[str, ...]
    bot_running: bool
    bot_real_room_id: int | None
    trigger_aliases: tuple[str, ...] = ()
    fuzzy_match: bool = False


@dataclass
class _Collection:
    generation: str
    room_id: int
    transcript_ids: list[int | str]
    texts: list[str]
    first_or_idle_task: asyncio.Task[None] | None = None
    total_task: asyncio.Task[None] | None = None


def _normalize_for_match(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if not character.isspace())


def _normalize_for_fuzzy(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        character
        for character in normalized
        if not character.isspace() and character not in _FUZZY_STRIP_PUNCTUATION
    )


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF)


def _split_pinyin(syllable: str) -> tuple[str, str]:
    for initial in _INITIALS:
        if syllable.startswith(initial):
            return initial, syllable[len(initial) :]
    return "", syllable


def _fuzzy_pinyin_key(syllable: str) -> str:
    initial, final = _split_pinyin(syllable)
    if initial == "zh":
        initial = "z"
    elif initial == "ch":
        initial = "c"
    elif initial == "sh":
        initial = "s"
    if final == "ing":
        final = "in"
    elif final == "eng":
        final = "en"
    return initial + final


def _is_near_pinyin(left: str, right: str) -> bool:
    left_init, left_fin = _split_pinyin(left)
    right_init, right_fin = _split_pinyin(right)
    same_init = left_init == right_init
    same_fin = left_fin == right_fin
    near_init = same_init or frozenset((left_init, right_init)) in _NEAR_INITIAL_PAIRS
    near_fin = same_fin or frozenset((left_fin, right_fin)) in _NEAR_FINAL_PAIRS
    if same_init and near_fin:
        return True
    if same_fin and near_init:
        return True
    return False


def _char_match_level(trigger_char: str, spoken_char: str) -> int:
    """Return 3=exact, 2=same fuzzy pinyin, 1=near pinyin, 0=unrelated."""
    if trigger_char == spoken_char:
        return 3
    trigger_readings = _CHAR_TO_PINYINS.get(trigger_char)
    spoken_readings = _CHAR_TO_PINYINS.get(spoken_char)
    if not trigger_readings or not spoken_readings:
        return 0
    trigger_keys = {_fuzzy_pinyin_key(reading) for reading in trigger_readings}
    spoken_keys = {_fuzzy_pinyin_key(reading) for reading in spoken_readings}
    if trigger_keys & spoken_keys:
        return 2
    for t_reading in trigger_readings:
        for s_reading in spoken_readings:
            if _is_near_pinyin(t_reading, s_reading):
                return 1
    return 0


def _fuzzy_match_chinese_trigger(trigger: str, text: str) -> bool:
    """Match a >=2-char Chinese trigger against spoken text using phonetic similarity."""
    cleaned_trigger = _normalize_for_fuzzy(trigger)
    length = len(cleaned_trigger)
    if length < 2:
        return False
    if not all(_is_cjk_char(ch) for ch in cleaned_trigger):
        return False
    cleaned_text = _normalize_for_fuzzy(text)
    if len(cleaned_text) < length:
        return False
    if cleaned_trigger in cleaned_text:
        return True

    for start in range(len(cleaned_text) - length + 1):
        window = cleaned_text[start : start + length]
        if not all(_is_cjk_char(ch) for ch in window):
            continue
        levels = [
            _char_match_level(t_ch, s_ch)
            for t_ch, s_ch in zip(cleaned_trigger, window)
        ]
        exact_count = sum(1 for level in levels if level == 3)
        same_or_exact = sum(1 for level in levels if level >= 2)
        near_or_better = sum(1 for level in levels if level >= 1)

        if length == 2:
            if same_or_exact == 2:
                return True
            if exact_count == 1 and near_or_better == 2:
                return True
        elif length == 3:
            if same_or_exact == 3:
                return True
            if exact_count >= 2 and near_or_better == 3:
                return True
            if exact_count == 2:
                mismatch_idx = levels.index(0)
                if cleaned_trigger[mismatch_idx] not in _CHAR_TO_PINYINS:
                    return True
        else:
            if same_or_exact >= length - 1 and near_or_better == length:
                return True
            if exact_count >= length - 1:
                return True

    return False


def _matches_any_trigger(runtime: VoiceDialogueRuntime, text: str) -> bool:
    candidates = tuple(
        candidate
        for source in (runtime.trigger_names, runtime.trigger_aliases)
        for candidate in source
        if isinstance(candidate, str) and candidate.strip()
    )
    if not candidates:
        return False

    normalized_text = _normalize_for_match(text)
    for candidate in candidates:
        normalized_candidate = _normalize_for_match(candidate)
        if normalized_candidate and normalized_candidate in normalized_text:
            return True

    if runtime.fuzzy_match:
        for candidate in candidates:
            if _fuzzy_match_chinese_trigger(candidate, text):
                return True

    return False


class VoiceDialogueCoordinator:
    def __init__(
        self,
        runtime_provider: Callable[[], VoiceDialogueRuntime],
        submit_request: Callable[[VoiceReplyRequest], str],
        emit_event: Callable[[str, dict], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._runtime_provider = runtime_provider
        self._submit_request = submit_request
        self._emit_event = emit_event
        self._clock = clock
        self._asr_state = "stopped"
        self._asr_generation: str | None = None
        self._asr_real_room_id: int | None = None
        self._collection: _Collection | None = None
        self._seen_generation: str | None = None
        self._seen_transcript_ids: set[int | str] = set()
        self._seen_transcript_order: deque[int | str] = deque()
        self._last_room_mismatch_warning: float | None = None
        self._owned_tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    async def handle_asr_event(self, event: object) -> None:
        if self._closed:
            return
        if not isinstance(event, dict) or not isinstance(event.get("data"), dict):
            return
        if event.get("type") == "asr_status":
            await self._handle_asr_status(event["data"])
            return
        if event.get("type") != "transcript":
            return

        data = event["data"]
        generation = data.get("session_generation")
        identifier = data.get("id")
        text = data.get("text")
        if (
            isinstance(generation, str)
            and self._asr_generation is not None
            and generation != self._asr_generation
        ):
            self._asr_state = "starting"
            self._asr_generation = generation
            self._asr_real_room_id = None
            self._reset_seen_generation(generation)
            await self._cancel_collection("session_changed")
            return
        if not (
            isinstance(generation, str)
            and generation == self._asr_generation
            and (type(identifier) is int or isinstance(identifier, str))
            and isinstance(text, str)
            and text.strip()
        ):
            return

        if generation != self._seen_generation:
            self._reset_seen_generation(generation)
        if not self._remember_transcript_id(identifier):
            return

        runtime = self._runtime_provider()
        collection = self._collection
        if collection is not None:
            if generation != collection.generation:
                return
            if not self._runtime_allows_collection(runtime, collection.room_id):
                reason = "config_disabled" if not runtime.enabled else "bot_stopped"
                if runtime.enabled and runtime.bot_running:
                    reason = "room_changed"
                await self._cancel_collection(reason)
                return
            await self._collect_follow_up(generation, identifier, text)
            return
        if not (
            not self._closed
            and runtime.enabled
            and runtime.bot_running
            and type(runtime.bot_real_room_id) is int
            and self._asr_state == "running"
            and type(self._asr_real_room_id) is int
            and runtime.bot_real_room_id == self._asr_real_room_id
        ):
            return
        if not _matches_any_trigger(runtime, text):
            return

        collection = _Collection(
            generation=generation,
            room_id=self._asr_real_room_id,
            transcript_ids=[identifier],
            texts=[text],
        )
        self._collection = collection
        self._emit_event(
            "detected",
            {"message": "检测到语音点名", "text": text[:MAX_COMBINED_TEXT_CHARS]},
        )
        collection.first_or_idle_task = self._create_timer(
            collection, FIRST_FOLLOW_UP_TIMEOUT_SECONDS
        )
        collection.total_task = self._create_timer(
            collection, TOTAL_TIMEOUT_SECONDS
        )

    async def _handle_asr_status(self, data: dict) -> None:
        state_value = data.get("state")
        state = state_value if isinstance(state_value, str) else "stopped"
        generation_value = data.get("session_generation")
        generation = generation_value if isinstance(generation_value, str) else None
        room_value = data.get("real_room_id")
        real_room_id = room_value if type(room_value) is int and room_value > 0 else None
        if (
            state == "reconnecting"
            and generation == self._asr_generation
            and real_room_id is None
        ):
            real_room_id = self._asr_real_room_id

        collection = self._collection
        cancellation_reason = None
        if collection is not None:
            if generation != collection.generation:
                cancellation_reason = "session_changed"
            elif state not in {"running", "reconnecting"}:
                cancellation_reason = "asr_stopped"
            elif real_room_id != collection.room_id:
                cancellation_reason = "room_changed"

        self._asr_state = state
        self._asr_generation = generation
        self._asr_real_room_id = real_room_id
        if generation != self._seen_generation:
            self._reset_seen_generation(generation)
        if cancellation_reason is not None:
            await self._cancel_collection(cancellation_reason)
        if self._closed:
            return
        self._warn_if_room_mismatch()

    def _reset_seen_generation(self, generation: str | None) -> None:
        self._seen_generation = generation
        self._seen_transcript_ids.clear()
        self._seen_transcript_order.clear()

    def _remember_transcript_id(self, identifier: int | str) -> bool:
        if identifier in self._seen_transcript_ids:
            return False
        if len(self._seen_transcript_order) >= MAX_DEDUPLICATION_IDS:
            oldest = self._seen_transcript_order.popleft()
            self._seen_transcript_ids.remove(oldest)
        self._seen_transcript_ids.add(identifier)
        self._seen_transcript_order.append(identifier)
        return True

    def _warn_if_room_mismatch(self) -> None:
        if self._closed:
            return
        runtime = self._runtime_provider()
        if not (
            runtime.enabled
            and runtime.bot_running
            and type(runtime.bot_real_room_id) is int
            and self._asr_state in {"running", "reconnecting"}
            and type(self._asr_real_room_id) is int
            and runtime.bot_real_room_id != self._asr_real_room_id
        ):
            return
        now = self._clock()
        if (
            self._last_room_mismatch_warning is not None
            and now - self._last_room_mismatch_warning
            < ROOM_MISMATCH_WARNING_SECONDS
        ):
            return
        self._last_room_mismatch_warning = now
        self._emit_event(
            "room_mismatch",
            {
                "message": "语音字幕与弹幕机器人不在同一直播间",
                "asr_real_room_id": self._asr_real_room_id,
                "bot_real_room_id": runtime.bot_real_room_id,
            },
        )

    @staticmethod
    def _runtime_allows_collection(
        runtime: VoiceDialogueRuntime, room_id: int
    ) -> bool:
        return (
            runtime.enabled
            and runtime.bot_running
            and type(runtime.bot_real_room_id) is int
            and runtime.bot_real_room_id == room_id
        )

    async def _collect_follow_up(
        self, generation: str, identifier: int | str, text: str
    ) -> None:
        collection = self._collection
        if (
            self._closed
            or collection is None
            or generation != collection.generation
            or generation != self._asr_generation
        ):
            return
        collection.transcript_ids.append(identifier)
        collection.texts.append(text)
        collected = len(collection.texts) - 1
        capped_texts = self._cap_texts(collection.texts)
        self._emit_event(
            "collecting",
            {
                "message": "正在收集后续语音字幕",
                "collected": collected,
                "max_follow_ups": MAX_FOLLOW_UP_TRANSCRIPTS,
                "text": capped_texts[-1],
            },
        )
        if collected >= MAX_FOLLOW_UP_TRANSCRIPTS:
            self._finalize(collection)
            return
        await self._cancel_task(collection.first_or_idle_task)
        if not self._closed and self._collection is collection:
            collection.first_or_idle_task = self._create_timer(
                collection, IDLE_TIMEOUT_SECONDS
            )

    def _create_timer(
        self, collection: _Collection, delay: float
    ) -> asyncio.Task[None] | None:
        if self._closed or self._collection is not collection:
            return None
        task = asyncio.create_task(self._timer(collection, delay))
        self._owned_tasks.add(task)
        task.add_done_callback(self._timer_done)
        return task

    def _timer_done(self, task: asyncio.Task[None]) -> None:
        self._owned_tasks.discard(task)
        if not task.cancelled():
            task.exception()

    async def _timer(self, collection: _Collection, delay: float) -> None:
        await asyncio.sleep(delay)
        if not self._closed and self._collection is collection:
            self._finalize(collection)

    @staticmethod
    async def _cancel_task(task: asyncio.Task[None] | None) -> None:
        if task is None or task is asyncio.current_task() or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    @staticmethod
    def _cap_texts(texts: list[str]) -> tuple[str, ...]:
        remaining = MAX_COMBINED_TEXT_CHARS
        capped = []
        for text in texts:
            item = text[:remaining]
            capped.append(item)
            remaining -= len(item)
        return tuple(capped)

    def _finalize(self, collection: _Collection) -> None:
        if self._closed or self._collection is not collection:
            return
        self._collection = None
        current_task = asyncio.current_task()
        for task in (collection.first_or_idle_task, collection.total_task):
            if task is not None and task is not current_task and not task.done():
                task.cancel()
        now = self._clock()
        request = VoiceReplyRequest(
            room_id=collection.room_id,
            session_generation=collection.generation,
            transcript_ids=tuple(collection.transcript_ids),
            texts=self._cap_texts(collection.texts),
            created_monotonic=now,
            expires_monotonic=now + VOICE_REQUEST_TTL_SECONDS,
        )
        result = self._submit_request(request)
        if result == "queued":
            self._emit_event("queued", {"message": "语音内容已进入回复队列"})
        elif result == "queue_full":
            self._emit_event(
                "queue_full", {"message": "语音回复队列已满，任务已丢弃"}
            )
        elif result == "unavailable":
            self._emit_event(
                "failed",
                {
                    "code": "bot_unavailable",
                    "message": "机器人不可用，语音任务已取消",
                },
            )

    async def _cancel_collection(self, reason: str) -> None:
        collection = self._collection
        if collection is None:
            return
        self._collection = None
        tasks = tuple(
            task
            for task in (collection.first_or_idle_task, collection.total_task)
            if task is not None
        )
        for task in tasks:
            if task is not asyncio.current_task() and not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if not self._closed or reason == "closed":
            self._emit_event(
                "cancelled",
                {"message": "语音对话收集已取消", "reason": reason},
            )

    async def on_config_changed(self) -> None:
        if self._closed:
            return
        collection = self._collection
        if collection is None:
            return
        runtime = self._runtime_provider()
        if not runtime.enabled:
            await self._cancel_collection("config_disabled")
        elif not runtime.bot_running or runtime.bot_real_room_id is None:
            await self._cancel_collection("bot_stopped")
        elif runtime.bot_real_room_id != collection.room_id:
            await self._cancel_collection("room_changed")

    async def on_bot_stopped(self) -> None:
        if self._closed:
            return
        await self._cancel_collection("bot_stopped")

    async def close(self) -> None:
        if self._closed:
            tasks = tuple(self._owned_tasks)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            return
        self._closed = True
        await self._cancel_collection("closed")
        tasks = tuple(self._owned_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
