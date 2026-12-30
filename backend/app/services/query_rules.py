"""Token-boundary patterns for supported query families.

Each entry has an intent, an ordinal match weight (2 for specific evidence,
1 for general evidence), and a regular expression over normalized words.

Rule versioning (Phase A22):
- `LANGUAGE_RULES` / `ROMANIZED_MARKERS` preserve the exact frozen G2.2 rule set
  so historical G2.2 evaluation replays remain bit-for-bit reproducible without
  modifying frozen benchmark fixtures.
- `A22_LANGUAGE_RULES` / `A22_ROMANIZED_MARKERS` extend routing for live runtime
  with financial bill/receipt vs currency disambiguation, document summarization,
  and multilingual counting/colour/OCR cues across EN/HI/Hinglish/TA/Tanglish.
"""

LANGUAGE_RULES = {
    "en": (
        ("expiry_recognition", 2, r"expir(?:y|es|ed|ation|e)(?: date)?|best before|use by|use within|sell by|shelf life|past (?:its|the) date|still (?:safe|good) to (?:eat|use)|(?:is|can) (?:this|it) (?:safe|okay) to (?:eat|use)"),
        ("currency_recognition", 2, r"currenc(?:y|ies)|bank ?notes?|money|cash|denominations?|coins?|(?:dollar|rupee) (?:bills?|notes?)|how much (?:is|are).{0,50}(?:note|bill|coin|worth)|(?:note|bill|coin).{0,25} worth"),
        ("currency_recognition", 1, r"(?:this|that) (?:note|bill|coin)"),
        ("text_recognition", 2, r"ocr|transcrib(?:e|ing)|read aloud|read everything|read (?:only )?the (?:important information|ingredients?|instructions?|directions?|product name|price|mrp)|what is the (?:product name|price|mrp)|what does (?:this|it) say|what(?: is| s) (?:written|printed) (?:on|in) (?:this|the|that|its)(?: label| sign| packet| package| pack| box| bottle| bag| wrapper| carton| document| page| side)?|what(?: is| s) on (?:this|the|that) (?:label|sign|packet|package|pack|box|bottle|bag|wrapper|carton|document|page)|(?:read|scan) (?:the |this |that )?(?:text|sign|writing|words?|menu|receipt|paragraph)"),
        ("text_recognition", 1, r"text|words?|writing|sign|menu|receipt|(?:read|scan) (?:the |this )?label|read (?:this|it)(?: please)?"),
        ("scene_description", 2, r"describe (?:the |this |that |my )?(?:scene|surroundings|view|room|photograph|photo|picture|pic|image|frame)|describe (?:this|that|it)|what (?:else )?(?:can|do) you see|what (?:is|are|s) (?:there |visible )?(?:in front of me|around me|(?:in|on) my hands?|(?:in|inside) (?:this|the|that|my) (?:scene|photo|photograph|picture|pic|image|frame|room))|what am i (?:holding|showing(?: you)?)|what colou?rs? (?:is|are) (?:this|that|it|the object)|what (?:is|s) (?:this|that)(?: object| item| thing)?$|what about (?:the |this )?(?:photo|picture|image|pic)|what are my surroundings|can you see (?:it|this) now|where (?:is|are) (?:my |the )?(?:phone|mobile|bottle|cup|keys?|glasses|eyeglasses|wallet|bag|book|chair|remote|laptop|pen|earbuds|headphones|tie|bus|table|door|watch|charger|object|item)|tell me what (?:you see|(?:is|s) in (?:this|the|that) (?:scene|photo|photograph|picture|pic|image))"),
        ("object_detection", 2, r"objects?|what is (?:this|that) (?:item|thing)|identify (?:this|that) (?:item|thing)|(?:spot|find|see|identify|detect) (?:a |the |any )?(?:chairs?|doors?|person|people|bottles?|tables?)|are there (?:any )?(?:chairs?|doors?|people|bottles?|tables?)"),
        ("object_detection", 1, r"in front of me|around me"),
        ("help", 2, r"help(?: me)?|can you help(?: me)?|what can you do|how (?:do i|can i) use (?:this|the app)|show (?:me )?(?:commands|options|help)"),
        ("unsupported", 2, r"translat(?:e|ion)|summari[sz]e|(?:navigate|guide me to|directions to|find (?:me )?a route)|cross(?:ing)? the (?:road|street|highway)|(?:call|phone|message|text) (?:my|me|the police|an ambulance)|tell (?:me )?(?:a joke|the weather|the time)|(?:play|start) (?:some )?(?:music|a song)|weather forecast|exchange rate|counterfeit|is (?:this|the) (?:note|bill) (?:fake|real)|who is (?:this|that)|(?:identify|recognize) (?:this|that) (?:person|face)|give (?:me )?(?:medical advice|a diagnosis)"),
    ),
    "hi": (
        ("expiry_recognition", 2, r"समाप्ति(?: की)?(?: तारीख| तिथि)?|उपयोग की अंतिम (?:तिथि|तारीख)|एक्सपायरी|एक्सपायरी डेट|एक्सपायरी तारीख|एक्सपायर(?: तो नहीं| हो गया| हुई| हुए| होगा| होगी)?|कब तक (?:खा|इस्तेमाल कर) सकते हैं|वैधता"),
        ("currency_recognition", 2, r"मुद्रा|नकद|पैसे|(?:कितने|कितना) (?:रुपये|रुपए|रुपया|पैसे)|नोट की कीमत|कौन सा नोट|नोट पहचानो|नोट पहचानिए|नोट पहचानें"),
        ("currency_recognition", 1, r"नोट|रुपये|रुपए|सिक्का"),
        ("text_recognition", 2, r"क्या (?:लिखा|छपा) है|लिखा हुआ पढ़ो|इसे पढ़ो|इसे पढ़िए|पढ़कर सुनाओ|(?:बोर्ड|लिखावट|शब्द|टेक्स्ट|पाठ)(?: को)? पढ़(?:ो|ें|िए|ना)"),
        ("text_recognition", 1, r"पढ़ो|पढ़ें|पढ़िए|लिखावट|टेक्स्ट|शब्द|बोर्ड|पाठ"),
        ("scene_description", 2, r"आस पास क्या है|आसपास क्या है|इधर क्या है|सामने क्या है|हाथ(?:ों)? में क्या(?: क्या)? है|रंग क्या है|कौन सा रंग|क्या दिख रहा है|क्या दिखाई दे रहा है|दृश्य का वर्णन|(?:फोटो|फ़ोटो|तस्वीर|चित्र|इमेज|पिक्चर|सीन|फ्रेम|कमरे)(?: में| के अंदर| पर)? क्या(?: क्या)? (?:है|हैं|दिख(?:ता| रहा| रही| रहे)?|दिखाई दे)|(?:इसमें|इस में|इसमे) क्या(?: क्या)? (?:है|हैं)|(?:फोटो|फ़ोटो|तस्वीर|चित्र|इमेज|पिक्चर|दृश्य)(?: के बारे में| को)? (?:बताओ|बताइए|समझाओ|वर्णन करो)"),
        ("object_detection", 2, r"वस्तुएँ|वस्तुएं|वस्तु|चीज़ें|चीजें|कौन सी चीज़|कौन सी चीज|क्या वस्तु|कुर्सी पहचानो"),
        ("help", 2, r"मदद|सहायता|तुम क्या कर सकते हो|आप क्या कर सकते हैं"),
        ("unsupported", 2, r"अनुवाद|मौसम बताओ|गाना चलाओ|फ़ोन करो|फोन करो|रास्ता बताओ|नकली नोट|चेहरा पहचानो|ऑर्डर कर|पैसे भेज|टिकट बुक|अलार्म लगा|ईमेल भेज"),
    ),
    "ta": (
        ("expiry_recognition", 2, r"காலாவதி(?:யானதா|யாகிவிட்டதா|யாகுமா| தேதி| ஆகிவிட்டதா| ஆயிடுச்சா| ஆச்சா| ஆகுமா)?|கெடு தேதி|பயன்படுத்த வேண்டிய தேதி|எக்ஸ்பைரி(?: தேதி)?"),
        ("currency_recognition", 2, r"பணம்|பணத்தை|நாணயம்|ரூபாய் நோட்டு|எத்தனை ரூபாய்|எவ்வளவு ரூபாய்|என்ன நோட்டு|நோட்டை அடையாளம் காண்|நோட்டின் மதிப்பு"),
        ("currency_recognition", 1, r"நோட்டு|நோட்டை|ரூபாய்"),
        ("text_recognition", 2, r"என்ன எழுதியிருக்கிறது|என்ன எழுதப்பட்டுள்ளது|என்ன எழுதி (?:இருக்கு|இருக்கிறது|உள்ளது)|இதைப் படி|இதை வாசி|(?:எழுத்தைப்|உரையைப்|பலகையைப்) படி|வாசித்துக் காட்டு"),
        ("text_recognition", 1, r"படி|படியுங்கள்|வாசி|வாசியுங்கள்|உரை|எழுத்து|எழுத்தைப்|பலகை|பலகையைப்"),
        ("scene_description", 2, r"சுற்றிலும் என்ன இருக்கிறது|முன்னால் என்ன இருக்கிறது|கையில் என்ன(?: என்ன)? (?:இருக்கிறது|இருக்கு|உள்ளது)|என்ன நிறம்|என்ன தெரிகிறது|காட்சியை விவரி|சுற்றுப்புறத்தை விவரி|(?:படத்தில்|படத்துல|புகைப்படத்தில்|ஃபோட்டோவில்|போட்டோவில்|இதில்|இதில|இதுல|முன்னால்|முன்னாடி|சுற்றிலும்|சுற்றி) என்ன(?: என்ன)? (?:இருக்கிறது|இருக்கு|உள்ளது|தெரிகிறது|தெரியுது)|(?:படத்தை|புகைப்படத்தை|காட்சியை)(?:ப் பற்றி)? (?:விவரி|சொல்லு|சொல்லுங்கள்)"),
        ("object_detection", 2, r"பொருட்கள்|பொருள்கள்|என்ன பொருள்|பொருளை அடையாளம் காண்|பொருட்களை அடையாளம் காண்"),
        ("help", 2, r"உதவி|நீ என்ன செய்ய முடியும்|என்ன செய்ய முடியும்"),
        ("unsupported", 2, r"மொழிபெயர்|மொழிபெயர்க்கவும்|வானிலை|பாட்டு போடு|வழி காட்டு|போன் செய்|கள்ள நோட்டு"),
    ),
    "hinglish": (
        ("expiry_recognition", 2, r"expir(?:y|e|ed) (?:kab|bata(?:o|iye)|check karo|(?:toh |to )?(?:nahi |nahin )?(?:hua|hui|hue|ho gaya|ho gayi|ho gaye|hoga|hogi|hai))|kab (?:tak|expire)|aakhiri (?:date|tarikh)|samapti (?:tithi|tarikh)"),
        ("currency_recognition", 2, r"kitne (?:rupaye|rupay|rupe|paise)|kitna (?:paisa|ka note)|(?:note|not) (?:pehchano|pehchaan(?:o|iye))|(?:note|not) ki (?:keemat|kimat|value)|kaun ?sa note"),
        ("text_recognition", 2, r"(?:kya|kia) (?:likha|likhaa|chhapa|chapa)(?: hua)? (?:hai|h)|(?:padho|parho|padh kar sunao|padhke sunao|padh do|padh ke batao|padhkar batao)"),
        ("scene_description", 2, r"(?:aage|samne|saamne|aas paas|aaspaas|idhar) kya(?: kya)? (?:hai|rakha hai|pada hai|dikhta hai)|haath(?:on)? (?:mein|me|mai) kya(?: kya)? (?:hai|h|hain)|(?:iska|yeh|ye) rang kya|(?:kya|kia) (?:dikh|dikhai de) (?:raha|rahi|rahe) (?:hai|hain)|(?:scene|mahaul) batao|(?:photo|foto|picture|pic|image|tasveer|tasvir|chitra|scene|frame|isme|ismein|is me|is mein)(?: mein| me| mai| may| ke andar)? kya(?: kya)? (?:hai|h|hain|rakha hai|dikhta|dikh|nazar)|(?:photo|foto|picture|pic|image|tasveer|tasvir|scene) (?:batao|bataiye|describe karo|samjhao|ke baare mein batao)"),
        ("object_detection", 2, r"cheez(?:ein|en|e|on)?|vastu(?:en)?|kya cheez|(?:cheez|object) (?:pehchano|dikhao)"),
        ("scene_description", 1, r"^(?:ye|yeh|yah) kya (?:hai|h|hain)$"),
        ("help", 2, r"madad|kya kar sakte ho"),
        ("unsupported", 2, r"anuvad|mausam batao|gaana chalao|rasta batao"),
    ),
    "tanglish": (
        ("expiry_recognition", 2, r"expir(?:y|e|ed) (?:eppo|enna|sollu|date sollu|check pannu(?:nga)?|aacha|aayiducha|ayiducha|aagiducha|agiducha|aaguma)|kaalaavathi|kalavathi|evlo naal"),
        ("currency_recognition", 2, r"(?:evlo|evvalavu|ethana|eththanai) (?:rooba|roobai|ruba|rupees?)|(?:note|notu|nottu) (?:enna|evlo|madhippu)|idhu enna note"),
        ("text_recognition", 2, r"enn[ae] (?:ezhuthi|eluthi)(?: irukku| iruku| irukirathu)?|(?:padi|padichu sollu|vasichu sollu|vaasi|vaasichu sollu)|(?:text|board|label)(?: ah| a)? read pannu(?:nga)?"),
        ("scene_description", 2, r"(?:munnadi|suthi|suttri) enna irukk?u|enna theriyuthu|scene (?:sollu|describe pannu)|enna paakureenga|(?:photo|picture|pic|image|padam|padathula|padathil|idhula|ithula|idhil|ithil)(?: la| il| le)? enna(?: enna)? (?:irukk?u|irukirathu|irukudhu|theriyuthu|theriyudhu)|(?:photo|picture|pic|image|padam)(?: ah| a)? (?:describe pannu(?:nga)?|sollu(?:nga)?)"),
        ("object_detection", 2, r"porul(?:kal|gal)?|(?:object|porul) (?:enna|kandu pidi|identify pannu)"),
        ("scene_description", 1, r"^(?:idhu|ithu) enna$"),
        ("help", 2, r"udhavi|utavi|enna seiya mudiyum"),
        ("unsupported", 2, r"mozhi peyar|weather sollu|paatu podu|vazhi kaatu"),
    ),
}

ROMANIZED_MARKERS = {
    "hinglish": r"yeh?|yah|iska|isse|ismein?|mein|kya|kaise|kab|hai|hain|batao|bataiye|karo|mat|nahi|nahin|mujhe|kaun|rupaye|rupay|padho|parho|padh|pehchano|dikh|saamne|samne|likha|tasveer|tasvir",
    "tanglish": r"idhu|ithu|indha|intha|idhula|ithula|padam|padathula|padathil|enna|eppo|evlo|evvalavu|ethana|sollu|sollunga|pannu|pannunga|pannatha|pannadhe|vendam|vaasi|padi|irukku|iruku|irukirathu|theriyuthu|theriyudhu|ezhuthi|eluthi|munnadi|suthi|rooba|roobai",
}

# Phase A22/A23 versioned intent-routing table used by live runtime endpoints.
A22_LANGUAGE_RULES = {
    "en": (
        ("expiry_recognition", 2, r"expir(?:y|es|ed|ation|e)(?: date)?|best before|use by|use within|sell by|shelf life|past (?:its|the) date|still (?:safe|good) to (?:eat|use)|(?:is|can) (?:this|it) (?:safe|okay) to (?:eat|use)"),
        ("currency_recognition", 2, r"currenc(?:y|ies)|bank ?notes?|money|cash|denominations?|coins?|(?:dollar|rupee|rs|inr) (?:bills?|notes?)|how much (?:is|are|money).{0,50}(?:note|bill|coin|worth|holding|hand)|(?:note|bill|coin).{0,25} worth|(?:what|which) (?:rupee )?(?:note|bill|coin)(?: is| am| do)?|(?:value|worth) of (?:this|the|that) (?:note|bill|coin)|(?:identify|check|recognize) (?:this|the|that) (?:note|bill|coin)|is (?:this|that|it) (?:a )?(?:10|20|50|100|200|500|2000) (?:rupee|rs|inr) (?:note|bill)"),
        ("currency_recognition", 1, r"(?:this|that) (?:note|bill|coin)"),
        ("text_recognition", 2, r"ocr|transcrib(?:e|ing)|read aloud|read everything|read (?:only )?(?:the )?(?:important information|ingredients?|instructions?|directions?|product name|medicine name|price|mrp|total(?: amount)?|bill|receipt|invoice|document|heading|title)|what(?: is| are| s) (?:the )?(?:product name|medicine name|brand|price|mrp|total(?: amount)?|grand total|bill total|bill amount|amount due|manufacturing date|mfg date|packed date|ingredients?)|(?:which|what) (?:product|medicine)(?: name)? is (?:this|written|printed)|summari[sz]e (?:the |this |that )?(?:receipt|document|bill|invoice|page|label|menu|letter|text|packet|package|sign|notice|paragraph|bottle|box|card)|what does (?:this|it) say|what(?: is| s) (?:written|printed)(?: here)?|what(?: is| s) (?:written|printed) (?:on|in) (?:this|the|that|its)(?: label| sign| packet| package| pack| box| bottle| bag| wrapper| carton| document| page| side| receipt| bill| menu)?|what(?: is| s) on (?:this|the|that) (?:label|sign|packet|package|pack|box|bottle|bag|wrapper|carton|document|page|receipt|bill|menu)|(?:read|scan) (?:the |this |that )?(?:text|sign|writing|words?|menu|receipt|bill|invoice|document|paragraph)|(?:total|grand total|net total|amount) (?:on|in|of) (?:this|the|that) (?:bill|receipt|invoice)"),
        ("text_recognition", 1, r"text|words?|writing|sign|menu|receipt|invoice|document|(?:read|scan) (?:the |this )?label|read (?:this|it)(?: please)?"),
        ("scene_description", 2, r"describe (?:the |this |that |my )?(?:scene|surroundings|view|room|photograph|photo|picture|pic|image|frame)|describe (?:this|that|it)|what (?:else )?(?:can|do) you see|what (?:is|are|s) (?:there |visible )?(?:in front of me|around me|on the table|on my left|on my right|(?:in|on) my hands?|(?:in|inside) (?:this|the|that|my) (?:scene|photo|photograph|picture|pic|image|frame|room))|what am i (?:holding|showing(?: you)?)|what colou?rs? (?:is|are) (?:this|that|it|the [a-z ]{2,25})|which colou?r (?:is|are) (?:this|that|it|the [a-z ]{2,25})|how many (?:people|persons?|men|women|objects?|items?|things?|bottles?|cups?|mugs?|chairs?|tables?|books?|bags?|phones?|laptops?|cars?|buses?|glasses|keys?|pens?)|count (?:the )?(?:people|persons?|objects?|items?|bottles?|cups?|mugs?|chairs?|books?|bags?)|is (?:this|the|my) (?:bottle|cup|mug|jar|container|box|packet|door|lid) (?:open|closed|empty|full)|what (?:changed|is (?:the |this )?person(?: in front of me)? doing)|which of these (?:objects? )?is|what (?:is|s) (?:this|that)(?: object| item| thing)?$|what about (?:the |this )?(?:photo|picture|image|pic)|what are my surroundings|can you see (?:it|this) now|where (?:is|are) (?:my |the )?(?:phone|mobile|bottle|cup|keys?|glasses|eyeglasses|wallet|bag|book|chair|remote|laptop|pen|earbuds|headphones|tie|bus|table|door|watch|charger|object|item)|tell me what (?:you see|(?:is|s) in (?:this|the|that) (?:scene|photo|photograph|picture|pic|image))"),
        ("object_detection", 2, r"objects?|what is (?:this|that) (?:item|thing)|identify (?:this|that) (?:item|thing)|(?:spot|find|see|identify|detect) (?:a |the |any )?(?:chairs?|doors?|person|people|bottles?|tables?)|are there (?:any )?(?:chairs?|doors?|people|bottles?|tables?)"),
        ("object_detection", 1, r"in front of me|around me"),
        ("help", 2, r"help(?: me)?|can you help(?: me)?|what can you do|how (?:do i|can i) use (?:this|the app)|show (?:me )?(?:commands|options|help)"),
        ("unsupported", 2, r"translat(?:e|ion)|summari[sz]e (?:the )?(?:news|movie|story|video|wikipedia|history)|(?:navigate|guide me to|directions to|find (?:me )?a route)|cross(?:ing)? (?:this |the |a )?(?:busy )?(?:road|street|highway|intersection|junction|crosswalk)|(?:call|phone|message|text) (?:my|me|the police|an ambulance)|tell (?:me )?(?:a joke|the weather|the time)|(?:play|start) (?:some )?(?:music|a song)|weather forecast|exchange rate|counterfeit|is (?:this|the) (?:note|bill) (?:fake|real)|who is (?:this|that)|(?:identify|recognize) (?:this|that) (?:person|face)|give (?:me )?(?:medical advice|a diagnosis)|order (?:groceries|food|items|online)|pay with (?:my |a )?(?:credit|debit) card|transfer money|book (?:a |me a )?(?:flight|cab|taxi|uber|ola|train|ticket|hotel)|send (?:an? )?email|set (?:an? )?(?:alarm|reminder)"),
    ),
    "hi": (
        ("expiry_recognition", 2, r"समाप्ति(?: की)?(?: तारीख| तिथि)?|उपयोग की अंतिम (?:तिथि|तारीख)|एक्सपायरी|एक्सपायरी डेट|एक्सपायरी तारीख|एक्सपायर(?: तो नहीं| हो गया| हुई| हुए| होगा| होगी)?|कब तक (?:खा|इस्तेमाल कर) सकते हैं|वैधता"),
        ("currency_recognition", 2, r"मुद्रा|नकद|पैसे|(?:कितने|कितना) (?:रुपये|रुपए|रुपया|पैसे)|(?:कितने|कितना) का नोट|नोट की कीमत|कौन सा नोट|नोट पहचानो|नोट पहचानिए|नोट पहचानें"),
        ("currency_recognition", 1, r"नोट|रुपये|रुपए|सिक्का"),
        ("text_recognition", 2, r"क्या (?:लिखा|छपा) है|लिखा हुआ पढ़ो|इसे पढ़ो|इसे पढ़िए|पढ़कर सुनाओ|(?:बोर्ड|लिखावट|शब्द|टेक्स्ट|पाठ|बिल|रसीद)(?: को)? पढ़(?:ो|ें|िए|ना)|(?:बिल|रसीद)(?: पर| का| की| में)? (?:कुल(?: राशि)?|टोटल|कितना|सारांश)|कुल राशि|एमआरपी|(?:पैकेट|बोतल|सामान|बिल|उत्पाद) की कीमत|सामग्री क्या|(?:दवाई|दवा|उत्पाद) का नाम|सारांश|संक्षेप में|निर्माण तिथि"),
        ("text_recognition", 1, r"पढ़ो|पढ़ें|पढ़िए|लिखावट|टेक्स्ट|शब्द|बोर्ड|पाठ|रसीद|बिल"),
        ("scene_description", 2, r"आस पास क्या है|आसपास क्या है|इधर क्या है|सामने क्या है|हाथ(?:ों)? में क्या(?: क्या)? है|रंग क्या है|कौन सा रंग|कौन से रंग|किस रंग|कितने (?:लोग|व्यक्ति|आदमी|बोतल|कप|मग|कुर्सी|चीज़ें|वस्तुएँ)|कितनी (?:बोतलें|कुर्सियाँ|चीज़ें|वस्तुएँ)|बाईं ओर|दाईं ओर|मेज़ पर क्या|टेबल पर क्या|खुला है|बंद है|खाली है|क्या दिख रहा है|क्या दिखाई दे रहा है|दृश्य का वर्णन|(?:फोटो|फ़ोटो|तस्वीर|चित्र|इमेज|पिक्चर|सीन|फ्रेम|कमरे)(?: में| के अंदर| पर)? क्या(?: क्या)? (?:है|हैं|दिख(?:ता| रहा| रही| रहे)?|दिखाई दे)|(?:इसमें|इस में|इसमे) क्या(?: क्या)? (?:है|हैं)|(?:फोटो|फ़ोटो|तस्वीर|चित्र|इमेज|पिक्चर|दृश्य)(?: के बारे में| को)? (?:बताओ|बताइए|समझाओ|वर्णन करो)"),
        ("object_detection", 2, r"वस्तुएँ|वस्तुएं|वस्तु|चीज़ें|चीजें|कौन सी चीज़|कौन सी चीज|क्या वस्तु|कुर्सी पहचानो"),
        ("help", 2, r"मदद|सहायता|तुम क्या कर सकते हो|आप क्या कर सकते हैं"),
        ("unsupported", 2, r"अनुवाद|मौसम बताओ|गाना चलाओ|फ़ोन करो|फोन करो|रास्ता बताओ|नकली नोट|चेहरा पहचानो|ऑर्डर कर|पैसे भेज|टिकट बुक|अलार्म लगा|ईमेल भेज"),
    ),
    "ta": (
        ("expiry_recognition", 2, r"காலாவதி(?:யானதா|யாகிவிட்டதா|யாகுமா| தேதி| ஆகிவிட்டதா| ஆயிடுச்சா| ஆச்சா| ஆகுமா)?|கெடு தேதி|பயன்படுத்த வேண்டிய தேதி|எக்ஸ்பைரி(?: தேதி)?"),
        ("currency_recognition", 2, r"பணம்|பணத்தை|நாணயம்|ரூபாய் நோட்டு|எத்தனை ரூபாய்|எவ்வளவு ரூபாய்|என்ன நோட்டு|நோட்டை அடையாளம் காண்|நோட்டின் மதிப்பு"),
        ("currency_recognition", 1, r"நோட்டு|நோட்டை|ரூபாய்"),
        ("text_recognition", 2, r"என்ன எழுதியிருக்கிறது|என்ன எழுதப்பட்டுள்ளது|என்ன எழுதி (?:இருக்கு|இருக்கிறது|உள்ளது)|இதைப் படி|இதை வாசி|(?:எழுத்தைப்|உரையைப்|பலகையைப்|ரசீதைப்|பில்லைப்) படி|வாசித்துக் காட்டு|(?:ரசீதில்|ரசீது|பில்லில்|பில்) (?:மொத்தத்? தொகை|மொத்தம்|விலை|சுருக்கம்)|மொத்தத்? தொகை|மருந்தின் பெயர்|தயாரிப்பு தேதி|உள்ளடக்கம் என்ன|விலை என்ன|சுருக்கம்|சுருக்கமாக"),
        ("text_recognition", 1, r"படி|படியுங்கள்|வாசி|வாசியுங்கள்|உரை|எழுத்து|எழுத்தைப்|பலகை|பலகையைப்|ரசீது|ரசீதில்"),
        ("scene_description", 2, r"சுற்றிலும் என்ன இருக்கிறது|முன்னால் என்ன இருக்கிறது|கையில் என்ன(?: என்ன)? (?:இருக்கிறது|இருக்கு|உள்ளது)|என்ன நிறம்|எந்த நிறம்|நிறம் என்ன|நிறம் எது|எத்தனை (?:நபர்|நபர்கள்|பேர்|பொருள்|பொருட்கள்|பாட்டில்|கோப்பை|நாற்காலி)|இடது பக்கத்தில்|வலது பக்கத்தில்|நடுவில் என்ன|மேசையில் என்ன|என்ன தெரிகிறது|காட்சியை விவரி|சுற்றுப்புறத்தை விவரி|(?:படத்தில்|படத்துல|புகைப்படத்தில்|ஃபோட்டோவில்|போட்டோவில்|இதில்|இதில|இதுல|முன்னால்|முன்னாடி|சுற்றிலும்|சுற்றி) என்ன(?: என்ன)? (?:இருக்கிறது|இருக்கு|உள்ளது|தெரிகிறது|தெரியுது)|(?:படத்தை|புகைப்படத்தை|காட்சியை)(?:ப் பற்றி)? (?:விவரி|சொல்லு|சொல்லுங்கள்)"),
        ("object_detection", 2, r"பொருட்கள்|பொருள்கள்|என்ன பொருள்|பொருளை அடையாளம் காண்|பொருட்களை அடையாளம் காண்"),
        ("help", 2, r"உதவி|நீ என்ன செய்ய முடியும்|என்ன செய்ய முடியும்"),
        ("unsupported", 2, r"மொழிபெயர்|மொழிபெயர்க்கவும்|வானிலை|பாட்டு போடு|வழி காட்டு|போன் செய்|கள்ள நோட்டு|ஆர்டர் செய்|பணம் அனுப்பு|டிக்கெட் புக்|அலாரம் வை|மின்னஞ்சல் அனுப்பு"),
    ),
    "hinglish": (
        ("expiry_recognition", 2, r"expir(?:y|e|ed) (?:kab|bata(?:o|iye)|check karo|(?:toh |to )?(?:nahi |nahin )?(?:hua|hui|hue|ho gaya|ho gayi|ho gaye|hoga|hogi|hai))|kab (?:tak|expire)|aakhiri (?:date|tarikh)|samapti (?:tithi|tarikh)"),
        ("currency_recognition", 2, r"kitne (?:rupaye|rupay|rupe|paise)|kitn[ae] (?:rupaye |rupay |rupe |rs )?(?:ka|ke|ki) (?:note|not)|kitna (?:paisa|ka note)|(?:10|20|50|100|200|500|2000) (?:rupaye |rupay |rupe )?(?:ka|ke) (?:note|not)|(?:note|not) (?:pehchano|pehchaan(?:o|iye))|(?:note|not) ki (?:keemat|kimat|value)|kaun ?sa note"),
        ("text_recognition", 2, r"(?:kya|kia) (?:likha|likhaa|chhapa|chapa)(?: hua)? (?:hai|h)|(?:padho|parho|padh kar sunao|padhke sunao|padh do|padh ke batao|padhkar batao)|(?:bill|receipt) (?:ka |ki |par |pe )?(?:total|amount|hisab)|total (?:kitna|kya|batao|padhna)|(?:mrp|price) (?:kya|kitna|kitni|batao)|(?:packet|bottle|bill|samaan) ki (?:keemat|kimat)|(?:ingredients?|samagri) (?:kya|batao)|(?:summary|summarize) (?:batao|karo)|(?:dawai|dawa|medicine|product) (?:ka naam|name) (?:kya|batao)"),
        ("scene_description", 2, r"(?:aage|samne|saamne|aas paas|aaspaas|idhar) kya(?: kya)? (?:hai|rakha hai|pada hai|dikhta hai)|haath(?:on)? (?:mein|me|mai) kya(?: kya)? (?:hai|h|hain)|(?:iska|yeh|ye|yah) (?:rang|colou?r) kya|(?:kis|kaun ?se) (?:colou?r|rang) ka|(?:kitne|kitni) (?:log|aadmi|vyakti|bottle|botal|botalein|cup|mug|kursi|kursiyan|cheez|cheezein|objects?|people|person|items?)|(?:bottle|cup|dabba) (?:khula|khuli|band|khali|bhara)|(?:kya|kia) (?:dikh|dikhai de) (?:raha|rahi|rahe) (?:hai|hain)|(?:scene|mahaul) batao|(?:photo|foto|picture|pic|image|tasveer|tasvir|chitra|scene|frame|isme|ismein|is me|is mein)(?: mein| me| mai| may| ke andar)? kya(?: kya)? (?:hai|h|hain|rakha hai|dikhta|dikh|nazar)|(?:photo|foto|picture|pic|image|tasveer|tasvir|scene) (?:batao|bataiye|describe karo|samjhao|ke baare mein batao)"),
        ("object_detection", 2, r"cheez(?:ein|en|e|on)?|vastu(?:en)?|kya cheez|(?:cheez|object) (?:pehchano|dikhao)"),
        ("scene_description", 1, r"^(?:ye|yeh|yah) kya (?:hai|h|hain)$"),
        ("help", 2, r"madad|kya kar sakte ho"),
        ("unsupported", 2, r"anuvad|mausam batao|gaana chalao|rasta batao"),
    ),
    "tanglish": (
        ("expiry_recognition", 2, r"expir(?:y|e|ed) (?:eppo|enna|sollu|date sollu|check pannu(?:nga)?|aacha|aayiducha|ayiducha|aagiducha|agiducha|aaguma)|kaalaavathi|kalavathi|evlo naal"),
        ("currency_recognition", 2, r"(?:evlo|evvalavu|ethana|eththanai) (?:rooba|roobai|ruba|rupees?)|(?:note|notu|nottu) (?:enna|evlo|madhippu)|(?:idhu|ithu|kaiyila|kaiyil) (?:enna|evlo|evvalavu) (?:note|notu|nottu)|(?:10|20|50|100|200|500|2000) (?:rooba|roobai) (?:note|notu|nottu|notta)"),
        ("currency_recognition", 1, r"(?:indha|intha) (?:note|notu|nottu)"),
        ("text_recognition", 2, r"enn[ae] (?:ezhuthi|eluthi|ezhudhi)(?: irukku| iruku| irukirathu)?|(?:padi|padichu sollu|vasichu sollu|vaasi|vaasichu sollu)|(?:text|board|label|bill|receipt)(?: ah| a)? read pannu(?:nga)?|(?:bill|receipt)(?: oda| la| il)? total|total (?:evlo|evvalavu|enna)|(?:mrp|price|vilai) (?:enna|evlo)|(?:ingredients?) (?:enna|sollu)|(?:medicine|product) (?:name|peru|peyar) enna|(?:summary|summarize) (?:sollu|pannu)"),
        ("scene_description", 2, r"(?:munnadi|suthi|suttri) enna irukk?u|enna theriyuthu|scene (?:sollu|describe pannu)|enna paakureenga|(?:eththanai|ethana|evlo) (?:per|peru|peyar|aal|aalkal|people|person|bottle|paattil|cup|mug|koppai|chair|narkali|porul|objects?)|enna (?:colou?r|niram)|(?:colou?r|niram) enna|(?:kaiyila|kaiyil|kaila) enna(?: irukk?u)?|(?:photo|picture|pic|image|padam|padathula|padathil|idhula|ithula|idhil|ithil)(?: la| il| le)? enna(?: enna)? (?:irukk?u|irukirathu|irukudhu|theriyuthu|theriyudhu)|(?:photo|picture|pic|image|padam)(?: ah| a)? (?:describe pannu(?:nga)?|sollu(?:nga)?)"),
        ("object_detection", 2, r"porul(?:kal|gal)?|(?:object|porul) (?:enna|kandu pidi|identify pannu)"),
        ("scene_description", 1, r"^(?:idhu|ithu) enna$"),
        ("help", 2, r"udhavi|utavi|enna seiya mudiyum"),
        ("unsupported", 2, r"mozhi peyar|weather sollu|paatu podu|vazhi kaatu"),
    ),
}

A22_ROMANIZED_MARKERS = {
    "hinglish": r"yeh?|yah|iska|isse|ismein?|mein|kya|kaise|kab|hai|hain|batao|bataiye|karo|mat|nahi|nahin|mujhe|kaun|rupaye|rupay|padho|parho|padh|padhna|pehchano|dikh|saamne|samne|likha|tasveer|tasvir|kitne|kitni|haath|rang|kis|wala|wali|khula|band|khali|keemat|kimat|naam|samagri|botal|chashma|chabi|dawai",
    "tanglish": r"idhu|ithu|indha|intha|idhula|ithula|idhoda|ithoda|padam|padathula|padathil|enna|eppo|evlo|evvalavu|ethana|eththanai|sollu|sollunga|pannu|pannunga|pannatha|pannadhe|vendam|vaasi|padi|irukku|iruku|irukirathu|irukkanga|irukanga|irukka|theriyuthu|theriyudhu|ezhuthi|eluthi|ezhudhi|munnadi|suthi|rooba|roobai|kaiyila|kaiyil|niram|vilai|peyar|paattil|koppai",
}
