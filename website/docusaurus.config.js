// Docs for msynth_heatmap (calibrated lesion heatmaps on M-SYNTH). Deployed under GitHub Pages /lesion_classifier/.
import {themes as prismThemes} from 'prism-react-renderer';

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: 'Lesion heatmaps',
  tagline: 'Calibrated lesion probability heatmaps and top-k places on M-SYNTH mammograms',
  favicon: 'img/favicon.ico',
  future: {v4: true},
  url: 'https://greasycat.github.io',
  baseUrl: '/lesion_classifier/',
  organizationName: 'greasycat',
  projectName: 'lesion_classifier',
  deploymentBranch: 'gh-pages',
  trailingSlash: false,
  onBrokenLinks: 'throw',
  i18n: {defaultLocale: 'en', locales: ['en']},
  // the viewer used to live at the site root: forward old viewer links (?id=..., ?mode=..., ?view=...) to /viewer/
  headTags: [{tagName: 'script', attributes: {}, innerHTML:
    "if (location.pathname.replace(/\\/$/, '') === '/lesion_classifier' && /[?&](id|mode|view)=/.test(location.search))" +
    " location.replace('/lesion_classifier/viewer/index.html' + location.search);"}],
  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {sidebarPath: './sidebars.js', routeBasePath: '/'},
        blog: false,
        theme: {customCss: './src/css/custom.css'},
      }),
    ],
  ],
  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      colorMode: {respectPrefersColorScheme: true},
      navbar: {
        title: 'Lesion heatmaps',
        items: [
          {type: 'docSidebar', sidebarId: 'guide', position: 'left', label: 'Guide'},
          {href: 'pathname:///lesion_classifier/viewer/index.html', label: 'Viewer', position: 'left'},
          {href: 'pathname:///lesion_classifier/candidates/index.html', label: 'Second opinions', position: 'left'},
        ],
      },
      footer: {style: 'light', copyright: 'M-SYNTH images: FDA VICTRE, CC0-1.0. Second-opinions viewer: CBIS-DDSM (TCIA, CC BY 3.0), CMMD / TOMPEI-CMMD (TCIA, CC BY 4.0), DMID (CC BY 4.0).'},
      prism: {theme: prismThemes.github, darkTheme: prismThemes.dracula, additionalLanguages: ['bash', 'yaml']},
    }),
};

export default config;
