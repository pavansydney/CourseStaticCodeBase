(function () {
    'use strict';

    const categories = { research: 'Research', releases: 'Releases', developer: 'Developer reading' };
    const select = document.getElementById('briefingEdition');
    const status = document.getElementById('briefingStatus');
    const content = document.getElementById('briefingContent');
    const warning = document.getElementById('briefingWarning');
    const errorBox = document.getElementById('briefingError');
    let archive;
    let collectionStatus;
    let edition;
    let filter = 'all';
    let requestNumber = 0;

    function validDate(value) {
        return typeof value === 'string' && Number.isFinite(Date.parse(value));
    }

    function validLink(value) {
        try {
            const url = new URL(value);
            return url.protocol === 'https:' && !url.username && !url.password;
        } catch {
            return false;
        }
    }

    function validSources(sources) {
        return Array.isArray(sources) && sources.length > 0 && sources.every(source =>
            typeof source.id === 'string' && typeof source.name === 'string' && validLink(source.url) &&
            ['ok', 'error'].includes(source.status) &&
            (source.status === 'error' ? typeof source.error === 'string' : Number.isInteger(source.recentItems) && Number.isInteger(source.rejected)));
    }

    function validateEdition(data) {
        if (data?.schemaVersion !== 1 || !/^\d{4}-\d{2}-\d{2}$/.test(data.date) ||
            !validDate(data.generatedAt) || !['complete', 'partial'].includes(data.coverage) ||
            data.windowDays !== 7 || !validSources(data.sources) || !Array.isArray(data.items) ||
            data.items.length > 28 || data.items.some(item =>
                typeof item.id !== 'string' || !item.id || typeof item.title !== 'string' || !item.title ||
                !validLink(item.url) || !validDate(item.publishedAt) || !categories[item.category] ||
                typeof item.readingLens !== 'string' || !Array.isArray(item.sources) || !item.sources.length ||
                item.sources.some(source => typeof source.name !== 'string' || !validLink(source.url)))) {
            throw new Error('The published edition has an invalid format.');
        }
        return data;
    }

    async function loadJson(url) {
        const response = await fetch(url, { cache: 'no-cache', signal: AbortSignal.timeout(15000) });
        if (!response.ok) throw new Error('Could not load published briefing data (HTTP ' + response.status + ').');
        return response.json();
    }

    function element(tag, text, className) {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        if (className) node.className = className;
        return node;
    }

    function link(text, url) {
        const node = element('a', text);
        node.href = url;
        node.target = '_blank';
        node.rel = 'noopener noreferrer';
        node.setAttribute('aria-label', text + ' (opens in a new tab)');
        return node;
    }

    function formatDate(date) {
        return new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeZone: 'UTC' }).format(new Date(date));
    }

    function card(item) {
        const article = element('article', undefined, 'briefing-card');
        const meta = element('div', undefined, 'briefing-card-meta');
        const date = element('time', 'Published ' + formatDate(item.publishedAt));
        date.dateTime = item.publishedAt;
        meta.append(element('span', categories[item.category], 'briefing-category'), date);
        const title = element('h3');
        title.append(link(item.title, item.url));
        const attribution = element('p', undefined, 'briefing-attribution');
        attribution.append(element('span', 'Via '));
        item.sources.forEach((source, index) => {
            if (index) attribution.append(document.createTextNode(' / '));
            attribution.append(link(source.name, source.url));
        });
        article.append(meta, title, element('p', 'Reading lens: ' + item.readingLens, 'briefing-lens'), attribution);
        return article;
    }

    function renderHeadlines() {
        const headlines = document.getElementById('briefingHeadlines');
        headlines.replaceChildren();
        const items = edition.items.filter(item => filter === 'all' || item.category === filter);
        document.getElementById('briefingCount').textContent = items.length + ' headline' + (items.length === 1 ? '' : 's') +
            ' in this selection. Newest per source, balanced across sources; not a best-of ranking.';
        if (!items.length) {
            headlines.append(element('p', 'No recent headlines in this selection. Explore the source links below.', 'briefing-note'));
            return;
        }
        function group(title, entries) {
            if (!entries.length) return;
            const section = element('section', undefined, 'briefing-group');
            const cards = element('div', undefined, 'briefing-cards');
            entries.forEach(item => cards.append(card(item)));
            section.append(element('h2', title), cards);
            headlines.append(section);
        }
        if (filter === 'all') {
            group('Five to explore', items.slice(0, 5));
            for (const [category, label] of Object.entries(categories)) {
                group('More ' + label.toLocaleLowerCase(), items.slice(5).filter(item => item.category === category));
            }
        } else {
            group(categories[filter], items);
        }
    }

    function renderEdition() {
        const latest = edition.date === archive.editions[0].date;
        const age = Date.now() - Date.parse(edition.generatedAt);
        const notes = [];
        if (!latest) notes.push('You are viewing an archived edition, not the latest collection.');
        if (latest && age > 36 * 3600000) notes.push('Stale edition: the last published collection is more than 36 hours old.');
        const failed = edition.sources.filter(source => source.status === 'error');
        if (failed.length) notes.push('Partial coverage: ' + failed.map(source => source.name).join(', ') + ' could not be collected.');
        if (latest && collectionStatus.successfulSources === 0) {
            notes.push('The most recent collection attempt failed for every source. This previous edition was retained.');
        }
        warning.textContent = notes.join(' ');
        warning.hidden = !notes.length;
        const collected = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(edition.generatedAt));
        status.textContent = 'Edition ' + edition.date + ' (UTC). Collected ' + collected + ' (your local time). ' +
            (edition.sources.length - failed.length) + '/' + edition.sources.length + ' sources available.';
        const coverage = document.getElementById('briefingCoverage');
        coverage.replaceChildren();
        const healthSources = latest && Date.parse(collectionStatus.attemptedAt) >= Date.parse(edition.generatedAt)
            ? collectionStatus.sources : edition.sources;
        for (const source of healthSources) {
            const row = element('li');
            row.append(link(source.name, source.url), document.createTextNode(source.status === 'ok'
                ? ': collected; ' + source.recentItems + ' recent matching items, ' + source.rejected + ' malformed entries rejected.'
                : ': collection failed (' + source.error + ').'));
            coverage.append(row);
        }
        renderHeadlines();
        content.hidden = false;
    }

    function showError(error) {
        console.error('AI briefing could not be displayed:', error);
        content.hidden = true;
        warning.hidden = true;
        status.textContent = 'Briefing unavailable.';
        document.getElementById('briefingErrorText').textContent = error.message + ' No fresh briefing is being claimed. Retry or use the source directory below.';
        errorBox.hidden = false;
    }

    async function loadEdition(date) {
        const request = ++requestNumber;
        content.hidden = true;
        errorBox.hidden = true;
        warning.hidden = true;
        status.textContent = 'Loading edition ' + date + '...';
        try {
            const data = validateEdition(await loadJson('data/ai-briefing/' + date + '.json'));
            if (request !== requestNumber) return;
            if (data.date !== date) throw new Error('The edition does not match the selected archive date.');
            edition = data;
            renderEdition();
        } catch (error) {
            if (request === requestNumber) showError(error);
        }
    }

    async function initialize() {
        select.disabled = true;
        errorBox.hidden = true;
        status.textContent = 'Loading the latest edition...';
        try {
            const [index, health] = await Promise.all([
                loadJson('data/ai-briefing/index.json'),
                loadJson('data/ai-briefing/status.json')
            ]);
            if (index?.schemaVersion !== 1 || !Array.isArray(index.editions) || !index.editions.length ||
                index.editions.length > 30 || index.editions.some(entry => !/^\d{4}-\d{2}-\d{2}$/.test(entry.date) || !validDate(entry.generatedAt)) ||
                health?.schemaVersion !== 1 || !validDate(health.attemptedAt) || !validSources(health.sources) ||
                health.successfulSources !== health.sources.filter(source => source.status === 'ok').length) {
                throw new Error('No valid daily edition has been published.');
            }
            archive = index;
            collectionStatus = health;
            select.replaceChildren();
            index.editions.forEach((entry, index) => {
                const option = element('option', entry.date + (index === 0 ? ' - latest' : ''));
                option.value = entry.date;
                select.append(option);
            });
            select.disabled = false;
            await loadEdition(select.value);
        } catch (error) {
            showError(error);
        }
    }

    select.addEventListener('change', () => loadEdition(select.value));
    document.getElementById('briefingRetry').addEventListener('click', initialize);
    document.querySelectorAll('.briefing-filters button').forEach(button => {
        button.addEventListener('click', () => {
            filter = button.dataset.category;
            document.querySelectorAll('.briefing-filters button').forEach(choice => {
                const active = choice === button;
                choice.classList.toggle('active', active);
                choice.setAttribute('aria-pressed', String(active));
            });
            renderHeadlines();
        });
    });
    initialize();
})();
