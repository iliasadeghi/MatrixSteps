# Offline assets

These files are bundled with the Windows build and served from the same origin
as the solver. Each package directory contains its upstream licence.

| Package on npm | Version | Files included |
| --- | --- | --- |
| [KaTeX](https://www.npmjs.com/package/katex/v/0.19.6) | 0.19.6 | Minified JS, CSS and all 20 WOFF2 fonts from dist |
| [Rubik](https://www.npmjs.com/package/@fontsource-variable/rubik/v/6.0.1) | 6.0.1 | Latin variable weight, normal style |
| [Roboto](https://www.npmjs.com/package/@fontsource-variable/roboto/v/6.0.1) | 6.0.1 | Latin variable weight, normal style |

The KaTeX stylesheet omits the legacy WOFF and TTF fallbacks. When updating,
keep the script, stylesheet and fonts at matching versions and run the offline
browser tests before shipping.
