/* On-device triage engine: exact JavaScript port of src/triage.py + src/safety.py + src/preprocess.py.
   Runs in the phone's browser, offline, no data leaves the device.  Parity with Python is tested (tests/parity). */
(function (root) {
  'use strict';
  let M = null, KI = {}, PH = [], YES = new Set(), NO = new Set(), UNK = new Set(), FLAGS = [], MENTAL = [], SERIOUS = [], CLS = [];
  const MAP = { 'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ۃ': 'ہ', 'ة': 'ہ', 'ۓ': 'ے' };

  function normalize(text) {
    let t = String(text).normalize('NFKC');
    t = Array.from(t).map(c => MAP[c] || c).join('');
    t = t.replace(/[ً-ٰٟـۖ-ۭ]/g, '');
    t = t.replace(/[۰-۹]/g, c => String(c.charCodeAt(0) - 0x06F0)).replace(/[٠-٩]/g, c => String(c.charCodeAt(0) - 0x0660));
    t = t.toLowerCase();
    t = t.replace(/[،؛؟۔!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]/g, ' ');
    t = t.replace(/(.)\1{2,}/g, '$1$1');
    return t.replace(/\s+/g, ' ').trim();
  }

  function init(model) {
    M = model; M.keys.forEach((k, i) => KI[k] = i); CLS = M.classes;
    PH = []; M.keys.forEach(k => [...M.symptoms[k].ur, ...M.symptoms[k].ro].forEach(p => PH.push([normalize(p), k])));
    YES = new Set(M.yes.map(normalize)); NO = new Set(M.no.map(normalize)); UNK = new Set(M.unknown.map(normalize));
    FLAGS = M.safety.flags.map(f => ({ type: f.type, label: f.label, res: f.pats.map(p => new RegExp(p)) }));
    MENTAL = M.safety.mental.pats.map(p => new RegExp(p));
    SERIOUS = CLS.map((c, i) => M.params.emergency_diseases.includes(c) ? i : -1).filter(i => i >= 0);
    return M;
  }
  async function load(url) { return init(await (await fetch(url || 'model.json')).json()); }

  /* ---------- safety ---------- */
  function redFlags(text) {
    const t = normalize(text);
    if (MENTAL.some(r => r.test(t))) return { type: M.safety.mental.type, label_ur: 'ذہنی صحت کی ہنگامی صورتحال', message_ur: M.safety.mental_msg };
    for (const f of FLAGS) if (f.res.some(r => r.test(t))) return { type: f.type, label_ur: f.label, message_ur: M.safety.emergency_msg };
    return null;
  }

  /* ---------- symptom extractor (TF-IDF char_wb 2-5 + one-vs-rest logistic regression, pruned) ---------- */
  function charWb(t) {
    const out = [];
    for (let w of t.split(/\s+/).filter(Boolean)) {
      w = ' ' + w + ' ';
      for (let n = 2; n <= 5; n++) { let off = 0; out.push(w.substr(off, n)); while (off + n < w.length) { off++; out.push(w.substr(off, n)); } }
    }
    return out;
  }
  function extract(text) {
    const t = normalize(text), found = new Set();
    PH.forEach(([p, k]) => { if (p && t.includes(p)) found.add(k); });
    const F = M.extractor.feat, cnt = new Map();
    charWb(t).forEach(g => { if (F[g]) cnt.set(g, (cnt.get(g) || 0) + 1); });
    let norm = 0; cnt.forEach((c, g) => { const v = (1 + Math.log(c)) * F[g][0]; norm += v * v; });
    norm = Math.sqrt(norm) || 1;
    const score = M.extractor.bias.slice();
    cnt.forEach((c, g) => { const v = (1 + Math.log(c)) * F[g][0] / norm, p = F[g][1]; for (let i = 0; i < p.length; i += 2) score[p[i]] += p[i + 1] * v; });
    score.forEach((s, i) => { if (s >= 0) found.add(M.keys[i]); });
    return found;
  }
  // voice gives several alternatives: take the one that yields the most symptoms
  function bestAlt(alts) {
    let best = alts[0] || '', n = -1;
    for (const a of alts) { const c = extract(a).size; if (c > n) { n = c; best = a; } }
    return best;
  }

  /* ---------- disease model + question selection ---------- */
  const entropy = p => -p.reduce((s, x) => { x = Math.min(Math.max(x, 1e-12), 1); return s + x * Math.log2(x); }, 0);
  function posterior(present, absent) {
    const lp = CLS.map((_, c) => {
      let s = 0; present.forEach(k => s += Math.log(M.theta[c][KI[k]])); absent.forEach(k => s += M.params.absent_w * Math.log(1 - M.theta[c][KI[k]])); return s * M.params.temp + M.params.prior_exp * Math.log(M.params.prior[c]); });
    const mx = Math.max(...lp), e = lp.map(x => Math.exp(x - mx)), z = e.reduce((a, b) => a + b, 0);
    return e.map(x => x / z);
  }
  function nextQuestion(present, absent, skipped) {
    let post = posterior(present, absent);
    const keep = new Set(post.map((p, i) => i).sort((a, b) => (post[b] - post[a]) || (a - b)).slice(0, M.params.topk_q));
    const p0 = posterior(present, new Set()), order = p0.map((p, i) => i).sort((a, b) => (p0[b] - p0[a]) || (a - b));      // anchored on what the person SAID
    const lead = order.slice(0, M.params.rel_n).filter(i => p0[i] >= M.params.rel_ratio * p0[order[0]]);
    post = post.map((p, i) => keep.has(i) ? p : 0); const zs = post.reduce((x, y) => x + y, 0); post = post.map(p => p / zs);
    const h0 = entropy(post); let best = [null, 0];
    for (const k of M.keys) {
      if (present.has(k) || absent.has(k) || skipped.has(k)) continue;
      const j = KI[k]; if (!lead.some(c => M.theta[c][j] >= M.params.rel_theta)) continue;      // only questions relevant to the leading disease(s)
      let py = 0; for (let c = 0; c < CLS.length; c++) py += post[c] * M.theta[c][j];
      if (!(py > 1e-6 && py < 1 - 1e-6)) continue;
      const T_ = M.params.temp, nz = a => { const z = a.reduce((x, y) => x + y, 0); return a.map(x => x / z); };
      const yes = nz(post.map((p, c) => p * Math.pow(M.theta[c][j], T_))), no = nz(post.map((p, c) => p * Math.pow(1 - M.theta[c][j], T_ * M.params.absent_w)));
      const gain = h0 - (py * entropy(yes) + (1 - py) * entropy(no));
      if (gain > best[1] + 1e-9) best = [k, gain];
    }
    return best;
  }
  function parseYesNo(text) {
    const t = normalize(text); if (!t || t.split(' ').length > 4) return null;
    const first = t.split(' ')[0];
    if (UNK.has(t)) return 'skip';
    if (NO.has(t) || ['نہیں', 'nahi', 'nahin', 'nai', 'no'].includes(first)) return 'no';
    if (YES.has(t) || ['ہاں', 'haan', 'han', 'جی', 'ji', 'jee', 'yes', 'bilkul'].includes(first)) return 'yes';
    return null;
  }
  const emergency = (st, flag) => ({ type: 'emergency', emergency: flag, message_ur: flag.message_ur, speak_ur: flag.message_ur, state: st });

  const SQ = {
    allergy: ['کیا ہونٹوں، چہرے یا گلے میں سوجن یا سانس لینے میں دشواری ہے؟', 'یہ شدید الرجی ہو سکتی ہے، فوراً ایمرجنسی جائیں۔'],
    asthma: ['کیا سانس اتنی پھول رہی ہے کہ پورا جملہ بولنا مشکل ہے، یا ہونٹ نیلے ہو رہے ہیں؟', 'یہ دمے کا شدید دورہ ہو سکتا ہے، فوراً ایمرجنسی جائیں۔'],
    chickenpox: ['کیا حاملہ خاتون، نوزائیدہ بچہ یا کمزور قوتِ مدافعت والا شخص گھر میں ہے، یا دانوں میں پیپ اور تیز بخار ہے؟', 'ایسی صورت میں آج ہی ڈاکٹر سے ملیں۔'],
    common_cold: ['کیا سانس لینے میں دشواری، سینے میں درد یا تین دن سے تیز بخار ہے؟', 'یہ عام نزلے سے زیادہ ہو سکتا ہے، جلد ڈاکٹر سے ملیں۔'],
    dengue: ['کیا ناک یا مسوڑھوں سے خون آ رہا ہے، پیٹ میں شدید درد یا مسلسل الٹیاں ہیں؟', 'یہ ڈینگی کی خطرناک علامات ہیں، فوراً ہسپتال جائیں۔'],
    diabetes: ['کیا بہت زیادہ غنودگی، سانس سے میٹھی بو، مسلسل الٹیاں یا بے ہوشی جیسی کیفیت ہے؟', 'شوگر بہت خطرناک حد پر ہو سکتی ہے، فوراً ایمرجنسی جائیں۔'],
    gastroenteritis: ['کیا پیشاب بہت کم یا بند ہے، منہ بہت خشک ہے، یا پاخانے/قے میں خون ہے؟', 'جسم میں پانی کی شدید کمی ہو سکتی ہے، فوراً ڈاکٹر یا ہسپتال جائیں۔'],
    gerd: ['کیا سینے کا درد بازو، جبڑے یا پسینے کے ساتھ ہے، یا کالا پاخانہ / خون کی قے ہوئی ہے؟', 'یہ دل یا معدے کی خطرناک حالت ہو سکتی ہے، فوراً ایمرجنسی جائیں۔'],
    heart_attack: ['کیا سینے میں دباؤ یا درد بازو، جبڑے یا کمر تک جا رہا ہے اور پسینہ آ رہا ہے؟', 'یہ دل کا دورہ ہو سکتا ہے، فوراً ایمرجنسی جائیں۔'],
    hepatitis_a: ['کیا مسلسل الٹیاں، بے حد غنودگی یا الجھن (ہوش میں کمی) ہے؟', 'جگر پر شدید اثر ہو سکتا ہے، فوراً ہسپتال جائیں۔'],
    hypertension: ['کیا شدید سر درد کے ساتھ نظر دھندلی، سینے میں درد یا بولنے میں دشواری ہے؟', 'بلڈ پریشر خطرناک حد پر ہو سکتا ہے، فوراً ایمرجنسی جائیں۔'],
    hypothyroidism: ['کیا بہت زیادہ غنودگی، جسم کا درجہ حرارت بہت کم یا سانس سست ہو گئی ہے؟', 'یہ تھائرائیڈ کی شدید کمی ہو سکتی ہے، فوراً ڈاکٹر کے پاس جائیں۔'],
    jaundice: ['کیا بے ہوشی، الجھن، خون کی قے یا بہت تیز بخار کے ساتھ پیٹ میں شدید درد ہے؟', 'یہ یرقان کی خطرناک حالت ہو سکتی ہے، فوراً ہسپتال جائیں۔'],
    malaria: ['کیا بہت تیز کپکپی کے ساتھ بخار، الجھن، دورے یا پیشاب کا رنگ بہت گہرا ہے؟', 'یہ ملیریا کی شدید قسم ہو سکتی ہے، فوراً ہسپتال جائیں۔'],
    migraine: ['کیا یہ زندگی کا سب سے شدید اچانک سر درد ہے، یا ساتھ کمزوری، بولنے میں دشواری یا گردن کی اکڑن ہے؟', 'یہ عام مائیگرین سے مختلف ہو سکتا ہے، فوراً ایمرجنسی جائیں۔'],
    peptic_ulcer: ['کیا خون کی قے، کالا پاخانہ یا پیٹ بالکل سخت اور شدید دردناک ہے؟', 'معدے میں خون یا سوراخ ہو سکتا ہے، فوراً ایمرجنسی جائیں۔'],
    pneumonia: ['کیا سانس بہت تیز ہے، ہونٹ نیلے ہیں یا بہت غنودگی / الجھن ہے؟', 'یہ نمونیہ کی شدید حالت ہو سکتی ہے، فوراً ہسپتال جائیں۔'],
    stroke: ['کیا چہرہ ایک طرف سے ٹیڑھا ہوا، بازو یا ٹانگ کمزور ہوئی، یا بولنے میں لکنت آئی؟', 'یہ فالج ہو سکتا ہے، ایک منٹ ضائع کیے بغیر ایمرجنسی جائیں۔'],
    tuberculosis: ['کیا کھانسی میں خون آیا ہے، یا سانس بہت پھول رہی ہے؟', 'یہ ٹی بی کی بڑھی ہوئی حالت ہو سکتی ہے، جلد ہسپتال جائیں۔'],
    typhoid: ['کیا پیٹ میں شدید درد، پاخانے میں خون یا الجھن / بہت غنودگی ہے؟', 'ٹائیفائیڈ کی پیچیدگی ہو سکتی ہے، فوراً ہسپتال جائیں۔'],
    uti: ['کیا پیشاب میں خون، کمر کے اطراف شدید درد یا کپکپی کے ساتھ تیز بخار ہے؟', 'گردے تک انفیکشن پہنچ سکتا ہے، آج ہی ڈاکٹر کو دکھائیں۔'],
    mood: ['کیا آپ کے ذہن میں خود کو نقصان پہنچانے کے خیالات آتے ہیں؟', 'براہِ کرم ابھی کسی قریبی بھروسے مند شخص کو بتائیں اور کسی ڈاکٹر یا ماہرِ نفسیات سے فوراً رابطہ کریں؛ آپ اکیلے نہیں ہیں۔']
  };
  function safetyAsk(st, present, absent, mood) {
    const post = posterior(present, absent), key = mood ? 'mood' : CLS[post.indexOf(Math.max(...post))];
    st.sq = key; const q = SQ[key][0] + ' (ہاں / نہیں)';
    return { type: 'safety', question_ur: q, speak_ur: q, state: st };
  }
  function step(state, o) {
    o = o || {};
    const st = Object.assign({ present: [], absent: [], skipped: [], n_q: 0, safety_done: false }, state || {});
    const present = new Set(st.present), absent = new Set(st.absent), skipped = new Set(st.skipped);
    let { text, answer, answer_text, pending, safety, add } = o;
    if (answer_text && pending) {
      const fl = redFlags(answer_text); if (fl) return emergency(st, fl);
      const yn = parseYesNo(answer_text);
      if (yn !== null) { if (pending === '__safety__') safety = yn; else answer = { symptom: pending, value: yn }; }
      else text = (text || '') + ' ' + answer_text;
    }
    if (safety != null) {
      if (safety === 'yes') { const m = st.sq && SQ[st.sq] ? SQ[st.sq][1] + (SQ[st.sq][1].includes('فوراً') && st.sq !== 'mood' ? ' ' + M.messages.emergency : '') : M.messages.emergency; return emergency(st, { type: 'screen', label_ur: 'خطرے کی علامات', message_ur: m }); }
      if (safety === 'no') st.safety_done = true;
    }
    if (answer && KI[answer.symptom] !== undefined) {
      const k = answer.symptom, v = answer.value;
      if (v === 'yes') { present.add(k); absent.delete(k); } else if (v === 'no') { absent.add(k); present.delete(k); } else skipped.add(k);
      st.n_q += 1;
    }
    if (text && text.trim()) {
      const fl = redFlags(text); if (fl) return emergency(st, fl);
      extract(text).forEach(k => { present.add(k); absent.delete(k); });
    }
    (add || []).forEach(k => { if (KI[k] !== undefined) { present.add(k); absent.delete(k); skipped.delete(k); } });
    st.present = [...present].sort(); st.absent = [...absent].sort(); st.skipped = [...skipped].sort();

    if (!present.size) return { type: 'unclear', message_ur: M.messages.unclear, speak_ur: M.messages.unclear, state: st, pending: pending || null };
    if (safety != null && safety !== 'no') return safetyAsk(st, present, absent, false);

    const post = posterior(present, absent), top = Math.max(...post), [key, gain] = nextQuestion(present, absent, skipped), P = M.params;
    const MIND = ['depression', 'irritability', 'mood_swings', 'restlessness', 'lack_of_concentration'], mood = [...present].every(k => MIND.includes(k));
    const done = mood || (top >= P.stop_conf && present.size >= P.min_present) || st.n_q >= P.max_q || key === null || gain < P.min_gain;
    if (!done) return { type: 'question', symptom: key, question_ur: M.symptoms[key].q, speak_ur: M.symptoms[key].q, state: st, progress: { asked: st.n_q, max: P.max_q } };
    if (!st.safety_done) return safetyAsk(st, present, absent, mood);

    const order = post.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
    const serious_p = SERIOUS.reduce((s, i) => s + post[i], 0);
    const r = { type: 'result', state: st, serious: serious_p >= P.serious_p || (present.has('chest_pain') && P.chest_combo.some(k => present.has(k))) || present.has('weakness_one_side') || (present.has('stiff_neck') && ['fever', 'headache', 'nausea', 'vomiting', 'chills'].some(k => present.has(k))), serious_p: Math.round(serious_p * 1000) / 1000,
      predictions: order.map(([p, i]) => ({ label: CLS[i], confidence: Math.round(p * 1000) / 1000 })),
      present_ur: [...present].sort().map(k => M.symptoms[k].ur[0]), absent_ur: [...absent].sort().map(k => M.symptoms[k].ur[0]) };
    return buildResult(r);
  }
  function buildResult(r) {
    r.predictions.forEach(p => { const c = M.kb[p.label]; p.name_ur = c.ur; p.name_en = c.en; });
    const top = M.kb[r.predictions[0].label]; r.sure = r.predictions[0].confidence >= 0.45;
    r.advice = { home: top.home, warn: top.warn, doctor: top.doctor }; r.disclaimer = M.disclaimer;
    const MILD = ['fever', 'cough', 'runny_nose', 'sneezing', 'congestion', 'throat_irritation', 'headache', 'body_ache', 'fatigue', 'chills', 'malaise', 'watering_eyes'];
    const pres = r.state.present || [], low = r.predictions[0].confidence < 0.25 && !r.serious;
    r.mood = pres.length > 0 && pres.every(k => ['depression', 'irritability', 'mood_swings', 'restlessness', 'lack_of_concentration'].includes(k));
    r.general = !r.mood && low && pres.every(k => MILD.includes(k));        // only mild, cold-like symptoms and no clear disease -> general viral/cold guidance
    const ci = CLS.indexOf(r.predictions[0].label), cover = pres.length ? pres.filter(k => M.theta[ci][KI[k]] >= 0.3).length / pres.length : 0;
    r.unmatched = !r.mood && low && !r.general && cover < 0.6;            // if the top disease explains most symptoms, still name it (as a low-confidence possibility)                             // unusual mix -> do NOT pretend; say it does not match and send to a doctor
    if (r.mood) {
      r.sure = false; r.serious = false;
      r.advice = { home: ['پوری نیند لیں اور روزانہ تھوڑی چہل قدمی کریں', 'کسی قریبی دوست یا گھر والے سے دل کی بات کریں', 'چائے، کافی اور موبائل کا زیادہ استعمال کم کریں'],
        warn: ['اداسی دو ہفتے سے زیادہ رہے یا روزمرہ کام متاثر ہوں', 'خود کو نقصان پہنچانے کے خیالات آئیں', 'نیند یا بھوک بہت بگڑ جائے'],
        doctor: 'اداسی اور چڑچڑاپن ذہنی دباؤ کی علامات ہو سکتی ہیں، یہ سر درد یا کسی جسمانی بیماری کی نشانی نہیں۔ ماہرِ نفسیات یا ڈاکٹر سے بات کرنا مفید رہے گا۔ اگر ساتھ سر درد، تھکاوٹ یا کوئی اور جسمانی علامت بھی ہے تو نیچے «مزید علامات شامل کریں» سے بتائیں۔' };
    } else if (r.general) {
      const fever = pres.includes('fever');
      r.advice = { home: ['آرام کریں اور نیند پوری لیں', 'پانی، شربت، سوپ اور ہلکی غذا لیں', fever ? 'ماتھے پر ٹھنڈے پانی کی پٹیاں رکھیں اور ہلکے کپڑے پہنیں' : 'گرم پانی / چائے اور بھاپ لیں'],
        warn: ['بخار تین دن سے زیادہ رہے یا بہت تیز ہو', 'سانس لینے میں دشواری، سینے میں درد', 'جسم پر دھبے یا گردن اکڑ جائے', 'مسلسل الٹیاں، بے ہوشی یا شدید کمزوری'],
        doctor: 'علامات بڑھیں، یا چھوٹے بچے، بزرگ یا حاملہ خاتون کو ہوں تو جلد ڈاکٹر سے ملیں۔' };
    } else if (r.unmatched) {
      const EYE = ['pain_behind_eyes', 'redness_of_eyes', 'watering_eyes', 'blurred_vision', 'sunken_eyes'], eye = pres.every(k => EYE.includes(k) || k === 'headache');
      r.advice = { home: ['آرام کریں اور پانی کافی پئیں', eye ? 'آنکھوں کو نہ مسلیں، موبائل / سکرین کم دیکھیں اور صاف ٹھنڈے پانی سے دھوئیں' : 'اپنی علامات اور ان کا وقت لکھ لیں تاکہ ڈاکٹر کو بتا سکیں'],
        warn: eye ? ['نظر اچانک دھندلی ہو جائے یا آنکھ بہت سرخ اور شدید دردناک ہو', 'تیز بخار یا شدید سر درد', 'آنکھ پر چوٹ لگے'] : ['علامات تیزی سے بڑھیں', 'سانس لینے میں دشواری یا سینے میں درد', 'بے ہوشی، شدید کمزوری یا مسلسل الٹیاں'],
        doctor: eye ? 'آنکھ کی تکلیف عام طور پر آنکھوں کے ڈاکٹر (Eye Specialist) کو دکھانی چاہیے۔ یہ ایپ صرف 21 عام بیماریوں (بخار، نزلہ، پیٹ، پیشاب، شوگر، بلڈ پریشر، دمہ وغیرہ) کے لیے ہے، اس میں آنکھ کی بیماریاں شامل نہیں۔' : 'آپ کی علامات کا ملاپ ان 21 عام بیماریوں سے واضح نہیں ملتا جو یہ ایپ جانتی ہے۔ بہتر ہے کہ جلد کسی ڈاکٹر سے معائنہ کروائیں۔' };
    }
    let rel = '';
    if (r.unmatched) { const pa = posterior(new Set(pres), new Set()), a = pa.indexOf(Math.max(...pa)), ci = M.theta[a], cov = pres.filter(k => ci[KI[k]] >= 0.3).length / (pres.length || 1);
      if (cov >= 0.5 && M.kb[CLS[a]]) rel = ' آپ کی بتائی ہوئی علامت عام طور پر «' + M.kb[CLS[a]].ur + '» سے جڑی ہوتی ہے، مگر باقی جوابات اس کی تصدیق نہیں کرتے۔'; }
    const intro = r.mood ? 'آپ نے صرف ذہنی کیفیت (اداسی / چڑچڑاپن وغیرہ) بتائی ہے۔ یہ ایپ جسمانی بیماریوں کے لیے ہے، اس لیے میں کوئی بیماری نہیں بتاؤں گا۔ ' + r.advice.doctor : r.unmatched ? 'آپ کی علامات ان بیماریوں سے پوری طرح میل نہیں کھاتیں جنہیں یہ ایپ پہچانتی ہے، اس لیے میں غلط اندازہ نہیں لگاؤں گا۔' + rel + ' مناسب ڈاکٹر سے معائنہ کروائیں۔' : r.general ? 'آپ کی علامات اتنی کم یا ملی جلی ہیں کہ کوئی ایک واضح بیماری طے نہیں ہو سکتی۔ عام طور پر ایسے ہلکے بخار یا تکلیف کی وجہ وائرل انفیکشن یا موسمی نزلہ زکام ہوتی ہے۔' : r.sure ? `آپ کی علامات سے ${top.ur} کا امکان لگتا ہے۔` : `میں پورے یقین سے نہیں کہہ سکتا، لیکن ${top.ur} کا امکان ہو سکتا ہے۔ ڈاکٹر سے ملنا بہتر ہے۔`;
    const parts = [intro, 'گھر پر خیال: ' + r.advice.home.join('۔ ') + '۔', 'ان باتوں پر فوراً ڈاکٹر کے پاس جائیں: ' + r.advice.warn.join('، ') + '۔', r.advice.doctor, M.disclaimer];
    if (r.serious) parts.unshift(M.messages.emergency);
    r.answer_ur = parts.join(' '); r.speak_ur = r.answer_ur; return r;
  }

  root.Engine = { load, init, normalize, extract, bestAlt, step, redFlags, posterior, parseYesNo, model: () => M };
  if (typeof module !== 'undefined') module.exports = root.Engine;
})(typeof window !== 'undefined' ? window : globalThis);
