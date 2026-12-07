// Hook UserPromptSubmit: lembra o Claude, a cada mensagem, de passar todo texto
// em português feito para pessoas pela skill humanizador-ptbr, sem precisar pedir.
// Funciona como o RTK: automático, global, em qualquer pasta e no VS Code.
// Se o repositório aberto já traz o próprio hook (.claude/hooks/humanizador.js),
// este fica calado para o lembrete não aparecer duas vezes.
const fs = require('fs')
const path = require('path')

const LEMBRETE =
  'Regra automática de escrita: todo texto em português feito para pessoas lerem ou ouvirem ' +
  '(roteiro, narração, legenda, título, descrição, post, e-mail, documentação, artigo, monografia, ' +
  'relatório do TCC) passa pela skill humanizador-ptbr antes de ser entregue, sem a usuária pedir. ' +
  'Em texto acadêmico, mantenha a formalidade, a ABNT, citações, números e resultados. ' +
  'Não se aplica a código, comentário de código, mensagem de commit nem a dados.'

let entrada = ''
process.stdin.setEncoding('utf8')
process.stdin.on('data', (pedaco) => (entrada += pedaco))
process.stdin.on('end', () => {
  let cwd = ''
  try {
    cwd = JSON.parse(entrada).cwd || ''
  } catch {
    // Sem JSON válido, segue com o diretório do processo.
  }
  const raiz = process.env.CLAUDE_PROJECT_DIR || cwd || process.cwd()
  const hookDoProjeto = path.join(raiz, '.claude', 'hooks', 'humanizador.js')
  const ehGlobal = path.resolve(__filename).toLowerCase() !== path.resolve(hookDoProjeto).toLowerCase()
  if (ehGlobal && fs.existsSync(hookDoProjeto)) process.exit(0)

  process.stdout.write(
    JSON.stringify({
      hookSpecificOutput: { hookEventName: 'UserPromptSubmit', additionalContext: LEMBRETE },
    }),
  )
  process.exit(0)
})
