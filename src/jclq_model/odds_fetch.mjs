// 可选的 500 赔率页读取器。只作一次普通 GET，不跟随重定向或重试拒绝的请求。
const url = process.argv[2]
if (!/^https:\/\/odds\.500\.com\/lq\/(rangfen|zongfen|ouzhi|shuju)\.php\?id=\d+&r=1$/.test(url)) {
  process.exit(2)
}
try {
  const r = await fetch(url, {
    redirect: 'error',
    signal: AbortSignal.timeout(6500),
    headers: {'Accept': 'text/html', 'Cache-Control': 'no-cache', 'User-Agent': 'JCLQ/1.0 (basketball price monitor)'}
  })
  const headers = {Date: r.headers.get('date'), Age: r.headers.get('age') || '0'}
  const body = r.ok ? Buffer.from(await r.arrayBuffer()) : Buffer.alloc(0)
  if (body.length > 4000000) process.exit(3)
  process.stdout.write(JSON.stringify({status: r.status, headers}) + '\n')
  process.stdout.write(body)
} catch {
  process.exitCode = 1
}
