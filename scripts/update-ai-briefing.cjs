const fs = require('node:fs/promises');
const path = require('node:path');
const { XMLParser, XMLValidator } = require('fast-xml-parser');

const SOURCES = [
    { id: 'hf-papers', name: 'Hugging Face Daily Papers', category: 'research', url: 'https://huggingface.co/papers', endpoint: 'https://huggingface.co/api/daily_papers', format: 'papers', hosts: ['huggingface.co', 'arxiv.org'] },
    { id: 'arxiv', name: 'arXiv Artificial Intelligence', category: 'research', url: 'https://arxiv.org/list/cs.AI/recent', endpoint: 'https://export.arxiv.org/api/query?search_query=cat%3Acs.AI&sortBy=submittedDate&sortOrder=descending&max_results=25', format: 'xml', hosts: ['arxiv.org'] },
    { id: 'openai', name: 'OpenAI News', category: 'releases', url: 'https://openai.com/news/', endpoint: 'https://openai.com/news/rss.xml', format: 'xml', hosts: ['openai.com'] },
    { id: 'hf-blog', name: 'Hugging Face Blog', category: 'developer', url: 'https://huggingface.co/blog', endpoint: 'https://huggingface.co/blog/feed.xml', format: 'xml', hosts: ['huggingface.co'] },
    { id: 'simon', name: "Simon Willison's Blog", category: 'developer', url: 'https://simonwillison.net/', endpoint: 'https://simonwillison.net/atom/everything/', format: 'xml', hosts: ['simonwillison.net'], aiOnly: true },
    { id: 'nvidia', name: 'NVIDIA Technical Blog', category: 'developer', url: 'https://developer.nvidia.com/blog/', endpoint: 'https://developer.nvidia.com/blog/feed/', format: 'xml', hosts: ['developer.nvidia.com'], aiOnly: true },
    { id: 'ms-research', name: 'Microsoft Research', category: 'research', url: 'https://www.microsoft.com/en-us/research/blog/', endpoint: 'https://www.microsoft.com/en-us/research/feed/', format: 'xml', hosts: ['www.microsoft.com'], aiOnly: true }
];
const MAX_BYTES = 2 * 1024 * 1024;
const DAY = 86400000;
const AI_TOPIC = /\b(ai|artificial intelligence|llms?|agents?|models?|machine learning|deep learning|neural|inference|transformers?|diffusion|reasoning|training|generative|rag|gpus?|cuda)\b/i;
const asArray = value => value === undefined ? [] : Array.isArray(value) ? value : [value];
const textValue = value => typeof value === 'string' ? value : value?.['#text'] || '';

function plainTitle(value) {
    return textValue(value)
        .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '')
        .replace(/<[^>]*>/g, '')
        .replace(/&(?:amp|lt|gt|quot|apos|#39);/g, entity => ({ '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&apos;': "'", '&#39;': "'" }[entity]))
        .replace(/\s+/g, ' ').trim().slice(0, 280);
}

function safeLink(raw, source) {
    const url = new URL(raw, source.url);
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || !source.hosts.includes(url.hostname)) {
        throw new Error('Unexpected article URL');
    }
    url.protocol = 'https:';
    url.hash = '';
    for (const key of [...url.searchParams.keys()]) {
        if (/^(utm_|fbclid$|gclid$)/i.test(key)) url.searchParams.delete(key);
    }
    return url.href;
}

function paperId(url) {
    return url.match(/(?:arxiv\.org\/(?:abs|pdf)\/|huggingface\.co\/papers\/)(\d{4}\.\d{4,5})(?:v\d+)?(?:[./?#]|$)/)?.[1];
}

function normalizeEntry(raw, source, now) {
    const title = plainTitle(raw.title);
    if (!title || !raw.url || !raw.date) throw new Error('Missing headline, link, or publication date');
    const url = safeLink(raw.url, source);
    const published = new Date(raw.date);
    if (!Number.isFinite(published.getTime()) || published.getTime() > now.getTime() + 300000) {
        throw new Error('Invalid or future publication date');
    }
    if (published.getTime() < now.getTime() - 7 * DAY || (source.aiOnly && !AI_TOPIC.test(title))) return null;
    const arxiv = paperId(url);
    return {
        id: arxiv ? 'arxiv:' + arxiv : url,
        title,
        url,
        publishedAt: published.toISOString(),
        category: source.category,
        sources: [{ id: source.id, name: source.name, url: source.url }],
        readingLens: source.category === 'research'
            ? 'Check the evaluation setup, baselines, and limitations before treating a research result as established.'
            : source.category === 'releases'
                ? 'Check availability, pricing, and the original announcement. Publisher claims are not independent evaluations.'
                : 'Look for reproducible examples, version requirements, and practical trade-offs in the original post.'
    };
}

function parseSource(body, source, now) {
    let entries;
    if (source.format === 'papers') {
        const data = JSON.parse(body);
        if (!Array.isArray(data)) throw new Error('Expected a paper array');
        entries = data.slice(0, 100).map(item => ({
            title: item.paper?.title,
            url: item.paper?.id ? 'https://huggingface.co/papers/' + item.paper.id : '',
            date: item.paper?.publishedAt
        }));
    } else {
        if (/<!DOCTYPE|<!ENTITY/i.test(body)) throw new Error('Feed entity declarations are not supported');
        const validation = XMLValidator.validate(body);
        if (validation !== true) throw new Error('Invalid XML feed');
        const parsed = new XMLParser({ ignoreAttributes: false, parseTagValue: false, trimValues: true }).parse(body);
        if (parsed.rss?.channel) {
            entries = asArray(parsed.rss.channel.item).map(item => ({
                title: item.title,
                url: textValue(item.link),
                date: item.pubDate || item['dc:date']
            }));
        } else if (parsed.feed) {
            entries = asArray(parsed.feed.entry).map(item => {
                const links = asArray(item.link);
                const link = links.find(link => !link['@_rel'] || link['@_rel'] === 'alternate');
                return { title: item.title, url: link?.['@_href'], date: item.published || item.updated };
            });
        } else {
            throw new Error('Response is not an RSS or Atom feed');
        }
    }
    const items = [];
    let rejected = 0;
    for (const entry of entries) {
        try {
            const item = normalizeEntry(entry, source, now);
            if (item) items.push(item);
        } catch {
            rejected++;
        }
    }
    if (entries.length && rejected === entries.length) throw new Error('No usable feed entries');
    return { items, rejected };
}

async function readBounded(response) {
    if (Number(response.headers.get('content-length')) > MAX_BYTES) throw new Error('Feed exceeds 2 MB limit');
    const chunks = [];
    let size = 0;
    for await (const chunk of response.body) {
        size += chunk.byteLength;
        if (size > MAX_BYTES) {
            throw new Error('Feed exceeds 2 MB limit');
        }
        chunks.push(Buffer.from(chunk));
    }
    return Buffer.concat(chunks).toString('utf8');
}

function selectItems(groups) {
    const ordered = groups.map(items => [...items].sort((a, b) => b.publishedAt.localeCompare(a.publishedAt)));
    const selected = [];
    const byId = new Map();
    const byTitle = new Map();
    // Round-robin keeps one high-volume feed from occupying the entire edition.
    for (let round = 0; round < 4; round++) {
        for (const items of ordered) {
            const item = items[round];
            if (!item) continue;
            const titleKey = item.title.toLocaleLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
            const existing = byId.get(item.id) || byTitle.get(titleKey);
            if (existing) {
                for (const source of item.sources) {
                    if (!existing.sources.some(entry => entry.id === source.id)) existing.sources.push(source);
                }
                continue;
            }
            const copy = structuredClone(item);
            selected.push(copy);
            byId.set(copy.id, copy);
            byTitle.set(titleKey, copy);
        }
    }
    return selected;
}

async function collect({ sources = SOURCES, now = new Date(), fetchImpl = fetch } = {}) {
    const groups = [];
    const statuses = [];
    // Sequential, bounded requests respect upstream services, including arXiv.
    for (const source of sources) {
        try {
            const response = await fetchImpl(source.endpoint, {
                signal: AbortSignal.timeout(20000),
                headers: { 'User-Agent': 'CloudvanaBriefing/1.0 (+https://cloudvana.vercel.app/ai-briefing.html)', Accept: 'application/rss+xml, application/atom+xml, application/json, application/xml, text/xml' }
            });
            if (!response.ok) throw new Error('HTTP ' + response.status);
            const { items, rejected } = parseSource(await readBounded(response), source, now);
            groups.push(items);
            statuses.push({ id: source.id, name: source.name, url: source.url, status: 'ok', recentItems: items.length, rejected });
        } catch (error) {
            groups.push([]);
            statuses.push({ id: source.id, name: source.name, url: source.url, status: 'error', error: error.message.slice(0, 200) });
        }
    }
    const successfulSources = statuses.filter(source => source.status === 'ok').length;
    const items = selectItems(groups);
    const status = {
        schemaVersion: 1,
        attemptedAt: now.toISOString(),
        successfulSources,
        totalSources: sources.length,
        sources: statuses
    };
    return {
        status,
        edition: successfulSources ? {
            schemaVersion: 1,
            date: now.toISOString().slice(0, 10),
            generatedAt: now.toISOString(),
            coverage: successfulSources === sources.length ? 'complete' : 'partial',
            windowDays: 7,
            items,
            sources: statuses
        } : null
    };
}

async function readIndex(directory) {
    try {
        const index = JSON.parse(await fs.readFile(path.join(directory, 'index.json'), 'utf8'));
        if (index.schemaVersion !== 1 || !Array.isArray(index.editions) || index.editions.some(entry => !/^\d{4}-\d{2}-\d{2}$/.test(entry.date))) {
            throw new Error('Invalid briefing archive index');
        }
        return index;
    } catch (error) {
        if (error.code === 'ENOENT') return { schemaVersion: 1, editions: [] };
        throw error;
    }
}

async function writeJson(filename, value) {
    const temporary = filename + '.tmp';
    await fs.writeFile(temporary, JSON.stringify(value, null, 2) + '\n');
    await fs.rename(temporary, filename);
}

async function publish(directory, result) {
    await fs.mkdir(directory, { recursive: true });
    const index = await readIndex(directory);
    await writeJson(path.join(directory, 'status.json'), result.status);
    if (!result.edition) return false;
    const edition = result.edition;
    await writeJson(path.join(directory, edition.date + '.json'), edition);
    const all = [
        { date: edition.date, generatedAt: edition.generatedAt, count: edition.items.length },
        ...index.editions.filter(entry => entry.date !== edition.date)
    ].sort((a, b) => b.date.localeCompare(a.date));
    await writeJson(path.join(directory, 'index.json'), { schemaVersion: 1, editions: all.slice(0, 30) });
    for (const entry of all.slice(30)) await fs.unlink(path.join(directory, entry.date + '.json'));
    return true;
}

async function main() {
    const result = await collect();
    for (const source of result.status.sources) {
        if (source.status === 'error') console.error(source.name + ': ' + source.error);
        else console.log(source.name + ': ' + source.recentItems + ' recent items; ' + source.rejected + ' rejected entries');
    }
    const published = await publish(path.join(__dirname, '..', 'data', 'ai-briefing'), result);
    if (!published) {
        console.error('All sources failed. Previous editions were preserved; collection status was updated.');
        process.exitCode = 1;
    } else {
        console.log('Published ' + result.edition.date + ': ' + result.edition.items.length + ' headlines (' + result.edition.coverage + ' coverage).');
    }
}

if (require.main === module) main().catch(error => {
    console.error('Briefing update failed:', error);
    process.exitCode = 1;
});
module.exports = { SOURCES, parseSource, normalizeEntry, selectItems, collect, publish };
