# PureCut engineering session 01

## Executive assessment

The strongest measured gain was in verifying masks on a long output. Identical checks took 58.7% less time. A short end-to-end test was slightly slower cold and faster warm. Real-world recognition accuracy remains unknown. The engine now handles several reproducible omissions in short scene sequences and sound checks, offers independently scheduled output sampling and uses the saved plan for a render. The existing private output remains uncertain.

Work is local on engineering/session-01, based on 74888e2. No media was published, uploaded or re-rendered for distribution. No commit, push or release was made.

## Evidence

| Area | Before | After |
|---|---|---|
| Two short R1 candidates, generated | 0.166 or 0.500 depending on order | 0.500 in either order, review only |
| Repeated blows, generated | Earlier aftermath lost | Both retained within existing bounds |
| Audible leaks in three negative controls | Two skipped, one passed | All three failed verification as expected |
| Center-only mute with no isolated comparison | Passed | Uncertain |
| Repeated fresh visual checks | 26 then 15 scored inputs | Equal counts |
| Long-output blur verification | 206.15 s | 85.18 s, identical report |
| Generated cold total / verification | 32.44 / 16.35 s | 32.93 / 16.71 s |
| Generated warm total / verification | 3.55 / 2.53 s | 3.27 / 2.25 s |
| Cold Python CPU / peak working set | 182.58 CPU s / 3.43 GB | 183.41 CPU s / 3.47 GB |
| Cold workspace / output | 1710804 / 459926 bytes | 1710788 / 459926 bytes |
| Generated editing and audio checks | All nine passed | All nine passed |
| Real detection precision, recall, false positives, missed seconds, mask IoU, audio and storytelling quality | NOT MEASURED | NOT MEASURED |

The nine check groups on the demo include playback, cuts, masks, mutes, subtitles, sync, source preservation and secondary picture and speech passes. Injected decisions test execution. No claim about general recognition follows. The optional audit bypasses proposal selection but shares a model with the detailed analyzer. No automated check can certify a film as clean.

## Engineering record

- [Baseline and independent local review](BASELINE.md)
- [Problems, severity, causes, resolutions and verification](FINDINGS.md)
- [Implementation, affected files and cache decisions](IMPLEMENTATION.md)
- [Benchmarks, limitations and reproduction](BENCHMARKS.md)
- [Test results](TEST_RESULTS.md) covering 552 passing tests, including the five installed-model tests
- [Failed experiments](FAILED_EXPERIMENTS.md)
- [Actual agent activity and research](AGENT_ACTIVITY.md)
- [Prioritized next session](NEXT_SESSION.md)

## Readiness and risk

| Use | Assessment |
|---|---|
| Personal | Suitable with local review. Resolve disputed or uncertain intervals before viewing with others. |
| Open-source alpha | Suitable for supervised testing with documented limits. Keep weights and private jobs separate. |
| Public beta | Defer. No representative held-out dataset, verified unattended workflow, channel-specific assurance or broad hardware coverage. |
| Commercial distribution | Defer. Establish product quality gates and review exact model artifacts, codecs, fonts, bundled libraries and optional AGPL components. |

Review [third-party notices](../../../THIRD_PARTY_NOTICES.md) before packaging. No new dependency was introduced. Persisted analysis and feedback can be sensitive even without pictures. Keep job folders local. Repair stopping uses observed counts, which cannot measure narrative improvement. A path can be reused outside PureCut, and grouped reads still depend on accurate decoder seeking. Unknown sounds, partial occlusion, background details and short appearances remain high priorities.

## الخلاصة للمالك

قبل الجلسة، بيوركت كان يقدر يقص ويموّه ويكتم، بس الفحص كان يعتمد وايد على نفس اختيارات الكاشف. ولقينا إن قائمة التعديلات اللي تنفتح الحين غير اللي انصنعت منها النسخة المحفوظة. الحين الفحص يرجع لقائمة نفس النسخة، وتقدر تحدد ملف ثاني إذا تبي.

في اختبار بلقطتين قصار، تبديل ترتيبهم كان ينزّل الدرجة من 0.500 إلى 0.166 ويضيّع التنبيه. عدّلنا التجميع وصارت 0.500 بالترتيبين. وإذا صار أكثر من ضربة بنفس اللقطة، الحين يتابع أثر كل ضربة. وفي ثلاث تجارب خلّينا الصوت الأصلي موجود عن قصد، والفحص القديم ما كشف الخلل. الحين كشف الثلاث. إذا ما قدر يتأكد من قناة الصوت الوسطية، يقول لك إن النتيجة مو مؤكدة.

فحص التمويه بروحه نزل من 206 إلى 85 ثانية، يعني وفرنا حوالي 59٪. تجربة الـ16 ثانية من البداية للنهاية أول مرة صارت أبطأ 1.5٪، ومع الكاش أسرع 7.9٪. هذي تجربة قصيرة وما نقدر نعمّمها على فيلم كامل. ما عندنا نسبة صادقة لتحسّن دقة الكشف لأن ما عندنا أفلام معلّمة بالكامل للمقارنة.

فحصنا 91 زوج من الصور بالأرقام، وموديل محلي فحص 40 صورة إضافية وما عطى تنبيه. ما شفت الفيلم بعيني ولا سمعت الصوت بنفسي. في موضع التمويه فيه للحين يخلّي بعض الأشكال تبين، والأصوات الحساسة بروحها للحين ما لها كاشف يعتمد عليه. النسخة القديمة ما تغيّرت.

أثناء التطوير جرّبنا نقيس الكاش باسمين مختلفين للملف وطلع إن فحص الناتج يبتدي من جديد. صححنا التجربة. وبعد صححنا بيانات اختبار ما كانت تطابق صيغة المشروع. بالنهاية نجح 552 اختبار. اشتغلنا بأسترا وأوبس ونيون وهيليوم وهايكو. استخدمنا موديلات المشروع المحلية، منها فريبيك وويـسبر وأومني، وما أضفنا موديل يديد.

تقدر تستخدمه شخصياً مع مراجعة، ونقدر نجرّبه كألفا مفتوحة المصدر. للحين مو جاهز للبيع أو للاعتماد عليه بدون مراجعة. أهم شي للجلسة الياية نجهّز عيّنات عليها تقييم بشري، ونقيس شنو يفوته، ونختبر الأصوات بروحها وثبات التمويه يوم الناس يتحركون ويتقاطعون.
