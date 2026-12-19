import puppeteer from 'puppeteer-core'

const APP = 'http://localhost:4173'
const OUT = '../docs/screenshots'
const TOKEN = process.env.TOKEN ?? ''
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome',
  headless: true,
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'],
})
const page = await browser.newPage()
await page.setViewport({ width: 1440, height: 1200, deviceScaleFactor: 1 })
await page.evaluateOnNewDocument((value) => {
  window.localStorage.setItem('inferscale.access_token', value)
}, TOKEN)
await page.goto(`${APP}/benchmarks`, { waitUntil: 'networkidle2' })
await sleep(4000)
await page.screenshot({ path: `${OUT}/benchmarks.png`, fullPage: true })
console.log('captured benchmarks.png')
await browser.close()
