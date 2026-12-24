// Project identity. The second repository changes this file, not the components.
export default defineAppConfig({
  // mark: a small image in public/ shown before the name.
  header: { title: 'StopTimes', mark: 'bUCR_logo.png' },
  seo: { titleTemplate: '%s - StopTimes', title: 'StopTimes' },
  github: {
    url: 'https://github.com/simovilab/databus-stop-times',
    branch: 'develop',
    rootDir: 'docs'
  },
  ui: {
    colors: { primary: 'brand', neutral: 'zinc' }
  }
})
