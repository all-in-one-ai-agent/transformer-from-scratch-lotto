"""동행복권 회차별 당첨번호 조회 페이지가 쓰는 주소에서 1회부터 최신 회차까지 받아 lotto.csv로 저장한다.
요청 한 번에 10회차 안팎이 오므로 겹치게 이동하며 요청하고, 요청 사이에 0.5초를 쉰다."""
import csv, json, time, urllib.request

URL = 'https://www.dhlottery.co.kr/lt645/selectPstLt645InfoNew.do?srchDir=center&srchLtEpsd={}'
HDR = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json', 'X-Requested-With': 'XMLHttpRequest'}


def get(n):
    req = urllib.request.Request(URL.format(n), headers=HDR)
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)['data']['list']


draws, n = {}, 1
while True:
    rows = get(n)
    new = {r['ltEpsd']: r for r in rows if r['ltEpsd'] not in draws}
    draws.update(new)
    if not new:                       # 더 이상 새 회차가 없으면 끝
        break
    n = max(draws) + 5                # center 요청은 앞뒤 회차를 함께 주므로 겹치게 이동한다
    time.sleep(0.5)

with open('lotto.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['회차', 'n1', 'n2', 'n3', 'n4', 'n5', 'n6', '보너스', '추첨일'])
    for k in sorted(draws):
        r = draws[k]
        w.writerow([k] + sorted(r[f'tm{i}WnNo'] for i in range(1, 7)) + [r['bnsWnNo'], r['ltRflYmd']])
missing = [k for k in range(1, max(draws) + 1) if k not in draws]
print('회차', len(draws), '최신', max(draws), '빠진 회차', missing[:10])
