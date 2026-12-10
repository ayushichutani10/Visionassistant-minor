"""Token-boundary patterns for supported query families.

Each entry has an intent, an ordinal match weight (2 for specific evidence,
1 for general evidence), and a regular expression over normalized words.
"""

LANGUAGE_RULES = {
    "en": (
        ("expiry_recognition", 2, r"expir(?:y|es|ed|ation|e)(?: date)?|best before|use by|use within|sell by|shelf life|past (?:its|the) date|still (?:safe|good) to (?:eat|use)|(?:is|can) (?:this|it) (?:safe|okay) to (?:eat|use)"),
        ("currency_recognition", 2, r"currenc(?:y|ies)|bank ?notes?|money|cash|denominations?|coins?|(?:dollar|rupee) (?:bills?|notes?)|how much (?:is|are).{0,50}(?:note|bill|coin|worth)|(?:note|bill|coin).{0,25} worth"),
        ("currency_recognition", 1, r"(?:this|that) (?:note|bill|coin)"),
        ("text_recognition", 2, r"ocr|transcrib(?:e|ing)|read aloud|what does (?:this|it) say|what(?: is| s) (?:written )?on (?:this|the) (?:label|sign)|(?:read|scan) (?:the |this |that )?(?:text|sign|writing|words?|menu|receipt|paragraph)"),
        ("text_recognition", 1, r"text|words?|writing|sign|menu|receipt|(?:read|scan) (?:the |this )?label|read (?:this|it)(?: please)?"),
        ("scene_description", 2, r"describe (?:the |this |my )?(?:scene|surroundings|view|room|photograph|photo|picture|image)|what (?:can|do) you see|what (?:is|s) (?:in front of me|around me|in (?:this|the) (?:scene|photo|picture|room))|what are my surroundings|tell me what you see"),
        ("object_detection", 2, r"objects?|what is (?:this|that) (?:item|thing)|identify (?:this|that) (?:item|thing)|(?:spot|find|see|identify|detect) (?:a |the |any )?(?:chairs?|doors?|person|people|bottles?|tables?)|are there (?:any )?(?:chairs?|doors?|people|bottles?|tables?)"),
        ("object_detection", 1, r"in front of me|around me"),
        ("help", 2, r"help(?: me)?|can you help(?: me)?|what can you do|how (?:do i|can i) use (?:this|the app)|show (?:me )?(?:commands|options|help)"),
        ("unsupported", 2, r"translat(?:e|ion)|summari[sz]e|(?:navigate|guide me to|directions to|find (?:me )?a route)|(?:call|phone|message|text) (?:my|me|the police|an ambulance)|tell (?:me )?(?:a joke|the weather|the time)|(?:play|start) (?:some )?(?:music|a song)|weather forecast|exchange rate|counterfeit|is (?:this|the) (?:note|bill) (?:fake|real)|who is (?:this|that)|(?:identify|recognize) (?:this|that) (?:person|face)|give (?:me )?(?:medical advice|a diagnosis)"),
    ),
    "hi": (
        ("expiry_recognition", 2, r"समाप्ति(?: की)?(?: तारीख| तिथि)?|उपयोग की अंतिम (?:तिथि|तारीख)|एक्सपायरी|एक्सपायरी डेट|एक्सपायरी तारीख|कब तक (?:खा|इस्तेमाल कर) सकते हैं|वैधता"),
        ("currency_recognition", 2, r"मुद्रा|नकद|पैसे|(?:कितने|कितना) (?:रुपये|रुपए|रुपया|पैसे)|नोट की कीमत|कौन सा नोट|नोट पहचानो|नोट पहचानिए|नोट पहचानें"),
        ("currency_recognition", 1, r"नोट|रुपये|रुपए|सिक्का"),
        ("text_recognition", 2, r"क्या लिखा है|लिखा हुआ पढ़ो|इसे पढ़ो|इसे पढ़िए|पढ़कर सुनाओ|(?:बोर्ड|लिखावट|शब्द|टेक्स्ट|पाठ)(?: को)? पढ़(?:ो|ें|िए|ना)"),
        ("text_recognition", 1, r"पढ़ो|पढ़ें|पढ़िए|लिखावट|टेक्स्ट|शब्द|बोर्ड|पाठ"),
        ("scene_description", 2, r"आस पास क्या है|आसपास क्या है|इधर क्या है|सामने क्या है|क्या दिख रहा है|क्या दिखाई दे रहा है|दृश्य का वर्णन"),
        ("object_detection", 2, r"वस्तुएँ|वस्तुएं|वस्तु|चीज़ें|चीजें|कौन सी चीज़|कौन सी चीज|क्या वस्तु|कुर्सी पहचानो"),
        ("help", 2, r"मदद|सहायता|तुम क्या कर सकते हो|आप क्या कर सकते हैं"),
        ("unsupported", 2, r"अनुवाद|मौसम बताओ|गाना चलाओ|फ़ोन करो|फोन करो|रास्ता बताओ|नकली नोट|चेहरा पहचानो"),
    ),
    "ta": (
        ("expiry_recognition", 2, r"காலாவதி(?:யானதா|யாகிவிட்டதா|யாகுமா| தேதி)?|கெடு தேதி|பயன்படுத்த வேண்டிய தேதி|எக்ஸ்பைரி(?: தேதி)?"),
        ("currency_recognition", 2, r"பணம்|பணத்தை|நாணயம்|ரூபாய் நோட்டு|எத்தனை ரூபாய்|எவ்வளவு ரூபாய்|என்ன நோட்டு|நோட்டை அடையாளம் காண்|நோட்டின் மதிப்பு"),
        ("currency_recognition", 1, r"நோட்டு|நோட்டை|ரூபாய்"),
        ("text_recognition", 2, r"என்ன எழுதியிருக்கிறது|என்ன எழுதப்பட்டுள்ளது|இதைப் படி|இதை வாசி|(?:எழுத்தைப்|உரையைப்|பலகையைப்) படி|வாசித்துக் காட்டு"),
        ("text_recognition", 1, r"படி|படியுங்கள்|வாசி|வாசியுங்கள்|உரை|எழுத்து|எழுத்தைப்|பலகை|பலகையைப்"),
        ("scene_description", 2, r"சுற்றிலும் என்ன இருக்கிறது|முன்னால் என்ன இருக்கிறது|என்ன தெரிகிறது|காட்சியை விவரி|சுற்றுப்புறத்தை விவரி"),
        ("object_detection", 2, r"பொருட்கள்|பொருள்கள்|என்ன பொருள்|பொருளை அடையாளம் காண்|பொருட்களை அடையாளம் காண்"),
        ("help", 2, r"உதவி|நீ என்ன செய்ய முடியும்|என்ன செய்ய முடியும்"),
        ("unsupported", 2, r"மொழிபெயர்|மொழிபெயர்க்கவும்|வானிலை|பாட்டு போடு|வழி காட்டு|போன் செய்|கள்ள நோட்டு"),
    ),
    "hinglish": (
        ("expiry_recognition", 2, r"expiry (?:kab|bata(?:o|iye)|check karo)|expire (?:hua|ho gaya)|kab (?:tak|expire)|aakhiri (?:date|tarikh)|samapti (?:tithi|tarikh)"),
        ("currency_recognition", 2, r"kitne (?:rupaye|rupay|rupe|paise)|kitna (?:paisa|ka note)|(?:note|not) (?:pehchano|pehchaan(?:o|iye))|(?:note|not) ki (?:keemat|kimat|value)|kaun ?sa note"),
        ("text_recognition", 2, r"(?:kya|kia) (?:likha|likhaa) hai|(?:padho|parho|padh kar sunao|padhke sunao|padh do|padh ke batao|padhkar batao)"),
        ("scene_description", 2, r"(?:aage|samne|saamne|aas paas|aaspaas|idhar) kya hai|kya dikh raha hai|(?:scene|mahaul) batao"),
        ("object_detection", 2, r"cheez(?:ein|en|e|on)?|vastu(?:en)?|kya cheez|(?:cheez|object) (?:pehchano|dikhao)"),
        ("help", 2, r"madad|kya kar sakte ho"),
        ("unsupported", 2, r"anuvad|mausam batao|gaana chalao|rasta batao"),
    ),
    "tanglish": (
        ("expiry_recognition", 2, r"expiry (?:eppo|enna|sollu|date sollu|check pannu(?:nga)?)|expire (?:aacha|aayiducha|ayiducha)|kaalaavathi|kalavathi|evlo naal"),
        ("currency_recognition", 2, r"(?:evlo|evvalavu|ethana|eththanai) (?:rooba|roobai|ruba|rupees?)|(?:note|notu|nottu) (?:enna|evlo|madhippu)|idhu enna note"),
        ("text_recognition", 2, r"enn[ae] (?:ezhuthi|eluthi)(?: irukku| iruku)?|(?:padi|padichu sollu|vasichu sollu|vaasi|vaasichu sollu)|(?:text|board|label)(?: ah| a)? read pannu(?:nga)?"),
        ("scene_description", 2, r"(?:munnadi|suthi|suttri) enna irukk?u|enna theriyuthu|scene (?:sollu|describe pannu)|enna paakureenga"),
        ("object_detection", 2, r"porul(?:kal|gal)?|(?:object|porul) (?:enna|kandu pidi|identify pannu)"),
        ("help", 2, r"udhavi|utavi|enna seiya mudiyum"),
        ("unsupported", 2, r"mozhi peyar|weather sollu|paatu podu|vazhi kaatu"),
    ),
}

ROMANIZED_MARKERS = {
    "hinglish": r"yeh?|iska|isse|ismein?|kya|kaise|kab|hai|hain|batao|bataiye|karo|mat|nahi|nahin|mujhe|kaun|rupaye|rupay|padho|parho|padh|pehchano",
    "tanglish": r"idhu|ithu|indha|intha|enna|eppo|evlo|evvalavu|ethana|sollu|sollunga|pannu|pannunga|pannatha|pannadhe|vendam|vaasi|padi|irukku|iruku|munnadi|suthi|rooba|roobai",
}
