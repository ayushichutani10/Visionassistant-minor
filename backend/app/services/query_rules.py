"""Token-boundary patterns for supported query families.

Each entry has an intent, an ordinal match weight (2 for specific evidence,
1 for general evidence), and a regular expression over normalized words.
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
        ("unsupported", 2, r"अनुवाद|मौसम बताओ|गाना चलाओ|फ़ोन करो|फोन करो|रास्ता बताओ|नकली नोट|चेहरा पहचानो"),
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
