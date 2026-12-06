const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { SOURCES, parseSource, normalizeEntry, selectItems, collect, publish } = require('../scripts/update-ai-briefing.cjs');

const now = new Date('2026-12-06T05:00:00.000Z');
const source = SOURCES.find(source => source.id === 'openai');
const rss = `<rss version="2.0"><channel><title>News</title>
<item><title>A new model &amp; evaluation</title><link>https://openai.com/news/example?utm_source=feed</link><pubDate>Sat, 05 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>Old model</title><link>https://openai.com/news/old</link><pubDate>Thu, 01 Jan 2026 10:00:00 GMT</pubDate></item>
<item><title>Future model</title><link>https://openai.com/news/future</link><pubDate>Sat, 12 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>Unsafe URL</title><link>javascript:alert(1)</link><pubDate>Sat, 05 Dec 2026 10:00:00 GMT</pubDate></item>
</channel></rss>`;

test('RSS parsing preserves provenance, filters the time window, and rejects bad dates and links', () => {
    const result = parseSource(rss, source, now);
    assert.equal(result.items.length, 1);
    assert.equal(result.rejected, 2);
    assert.equal(result.items[0].title, 'A new model & evaluation');
    assert.equal(result.items[0].url, 'https://openai.com/news/example');
    assert.equal(result.items[0].publishedAt, '2026-12-05T10:00:00.000Z');
    assert.equal(result.items[0].sources[0].name, 'OpenAI News');
    assert.throws(() => parseSource('<html><body>Not a feed</body></html>', source, now), /not an RSS or Atom/);
    assert.throws(() => parseSource('<!DOCTYPE rss [<!ENTITY x "value">]><rss/>', source, now), /entity declarations/);
});

test('Atom and daily-paper records merge the same arXiv paper instead of duplicating highlights', () => {
    const arxiv = SOURCES.find(source => source.id === 'arxiv');
    const papers = SOURCES.find(source => source.id === 'hf-papers');
    const atom = `<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<title>AI evaluation methods</title><published>2026-12-05T12:00:00Z</published>
<link rel="alternate" href="http://arxiv.org/abs/2612.01234v2"/>
</entry></feed>`;
    const first = parseSource(atom, arxiv, now).items;
    const second = parseSource(JSON.stringify([{ paper: {
        id: '2612.01234', title: 'AI evaluation methods', publishedAt: '2026-12-05T12:00:00Z'
    } }]), papers, now).items;
    const items = selectItems([first, second]);
    assert.equal(items.length, 1);
    assert.equal(items[0].id, 'arxiv:2612.01234');
    assert.equal(items[0].sources.length, 2);
    assert.equal(items[0].url, 'https://arxiv.org/abs/2612.01234v2');
});

test('selection is source-balanced and caps high-volume feeds without inventing summaries', () => {
    const group = Array.from({ length: 10 }, (_, i) => normalizeEntry({
        title: 'Model evaluation ' + i,
        url: 'https://openai.com/news/example-' + i,
        date: new Date(now.getTime() - (i + 1) * 3600000).toISOString()
    }, source, now));
    const other = normalizeEntry({
        title: 'Independent AI tooling', url: 'https://simonwillison.net/example/', date: '2026-12-04T10:00:00Z'
    }, SOURCES.find(source => source.id === 'simon'), now);
    const selected = selectItems([group, [other]]);
    assert.equal(selected.length, 5);
    assert.equal(selected[1].title, 'Independent AI tooling');
    assert.equal(selected[0].title, 'Model evaluation 0');
    assert.equal(selected.filter(item => item.sources[0].id === 'openai').length, 4);
    assert.ok(selected.every(item => !Object.hasOwn(item, 'summary')));
});

test('collection reports partial failures and rejects oversized responses explicitly', async () => {
    const result = await collect({
        sources: [source, SOURCES[0], SOURCES[1]], now,
        fetchImpl: async url => {
            if (url === source.endpoint) return new Response(rss);
            if (url === SOURCES[0].endpoint) return new Response('', { status: 429 });
            return new Response('oversized', { headers: { 'content-length': String(3 * 1024 * 1024) } });
        }
    });
    assert.equal(result.edition.coverage, 'partial');
    assert.equal(result.status.successfulSources, 1);
    assert.equal(result.edition.items.length, 1);
    assert.match(result.status.sources[1].error, /HTTP 429/);
    assert.match(result.status.sources[2].error, /2 MB/);
    const failed = await collect({ sources: [source], now, fetchImpl: async () => new Response('', { status: 503 }) });
    assert.equal(failed.edition, null);
    assert.equal(failed.status.successfulSources, 0);
});

test('publishing archives daily editions, replaces same-day runs, and preserves history on total failure', async () => {
    const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'cloudvana-briefing-'));
    const files = [];
    try {
        const result = await collect({ sources: [source], now, fetchImpl: async () => new Response(rss) });
        assert.equal(await publish(directory, result), true);
        await publish(directory, result);
        let index = JSON.parse(await fs.readFile(path.join(directory, 'index.json'), 'utf8'));
        assert.equal(index.editions.length, 1);
        const original = await fs.readFile(path.join(directory, result.edition.date + '.json'), 'utf8');
        const failed = await collect({ sources: [source], now, fetchImpl: async () => new Response('', { status: 503 }) });
        assert.equal(await publish(directory, failed), false);
        assert.equal(await fs.readFile(path.join(directory, result.edition.date + '.json'), 'utf8'), original);
        assert.equal(JSON.parse(await fs.readFile(path.join(directory, 'status.json'), 'utf8')).successfulSources, 0);
        for (let i = 1; i <= 31; i++) {
            const time = new Date(now.getTime() + i * 86400000);
            const copy = structuredClone(result);
            copy.edition.date = time.toISOString().slice(0, 10);
            copy.edition.generatedAt = time.toISOString();
            copy.status.attemptedAt = time.toISOString();
            await publish(directory, copy);
        }
        index = JSON.parse(await fs.readFile(path.join(directory, 'index.json'), 'utf8'));
        assert.equal(index.editions.length, 30);
        await assert.rejects(fs.readFile(path.join(directory, result.edition.date + '.json')), { code: 'ENOENT' });
    } finally {
        files.push(...await fs.readdir(directory));
        for (const file of files) await fs.unlink(path.join(directory, file));
        await fs.rmdir(directory);
    }
});
