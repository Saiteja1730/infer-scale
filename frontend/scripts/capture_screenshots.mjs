/**
 * Capture the dashboard screenshots from a running stack.
 *
 * The stack must already be up: the gateway on :8000 and `npm run preview` on
 * :4173. Activity for the scheduler shot is generated from two Playground tabs
 * in this browser, so the requests are genuinely in flight while the
 * scheduler page is photographed.
 *
 *   TOKEN=<access token> node scripts/capture_screenshots.mjs
 */
import puppeteer from 'puppeteer-core'

const APP = 'http://localhost:4173'
const OUT = '../docs/screenshots'
const TOKEN = process.env.TOKEN ?? ''

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function prepare(page) {
  await page.setViewport({ width: 1440, height: 1100, deviceScaleFactor: 1 })
  await page.evaluateOnNewDocument((value) => {
    window.localStorage.setItem('inferscale.access_token', value)
  }, TOKEN)
}

async function sendFromPlayground(page, prompt) {
  await page.goto(`${APP}/playground`, { waitUntil: 'domcontentloaded' })
  await sleep(1200)
  const textarea = await page.$('textarea')
  if (!textarea) throw new Error('playground textarea not found')
  await textarea.click()
  await textarea.type(prompt)
  for (const candidate of await page.$$('button')) {
    const text = await candidate.evaluate((element) => element.textContent ?? '')
    if (text.trim() === 'Send') {
      await candidate.click()
      return
    }
  }
  throw new Error('send button not found')
}

async function main() {
  if (!TOKEN) throw new Error('TOKEN is required')

  const browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome',
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'],
  })

  const senderA = await browser.newPage()
  const senderB = await browser.newPage()
  const viewer = await browser.newPage()
  for (const page of [senderA, senderB, viewer]) await prepare(page)

  await sendFromPlayground(senderA, 'Explain how a KV cache grows with context length, compute it for 24 layers, and say what an operator should watch under load.')
  await sendFromPlayground(senderB, 'Write a Python function that batches database writes and explain how a partial failure should be handled.')

  await viewer.goto(`${APP}/scheduler`, { waitUntil: 'domcontentloaded' })
  await sleep(1500)
  await viewer.screenshot({ path: `${OUT}/request-scheduler.png`, fullPage: true })
  console.log('captured request-scheduler.png')

  await viewer.goto(`${APP}/router`, { waitUntil: 'networkidle2' })
  await sleep(1200)
  for (const candidate of await viewer.$$('button')) {
    const text = await candidate.evaluate((element) => element.textContent ?? '')
    if (text.includes('Route it')) {
      await candidate.click()
      break
    }
  }
  await sleep(1500)
  await viewer.screenshot({ path: `${OUT}/model-router.png`, fullPage: true })
  console.log('captured model-router.png')

  // Phase 4: the Benchmark Laboratory reads stored runs, so it needs both the
  // cache-off and cache-on sweeps ingested before this is captured.
  await viewer.goto(`${APP}/benchmarks`, { waitUntil: 'networkidle2' })
  await sleep(2500)
  await viewer.screenshot({ path: `${OUT}/benchmarks.png`, fullPage: true })
  console.log('captured benchmarks.png')

  await browser.close()
}

main().catch((error) => {
  console.error(error)
  process.exit(1)
})
