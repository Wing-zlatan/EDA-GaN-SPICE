import java.lang.instrument.ClassFileTransformer;
import java.security.ProtectionDomain;
import org.objectweb.asm.*;
import org.objectweb.asm.tree.*;

public final class GanNativeStop implements ClassFileTransformer, Opcodes {
    private static final String NLOPT = "com/platformda/optimize/algorithm/NLOPT";
    private static final String OPTIMIZER = "com/platformda/optimize/Optimizer";
    private static final String EXECUTOR = "com/platformda/extraction/optimize/OptExecutor";
    private static final String PEI_BATCH = "com/platformda/simulate/pei/BasePeiSimulator";

    private static MethodInsnNode control(String method, String descriptor) {
        return new MethodInsnNode(INVOKESTATIC, "gan/runtime/GanNativeControl", method, descriptor, false);
    }

    @Override
    public byte[] transform(ClassLoader loader, String name, Class<?> type,
                            ProtectionDomain domain, byte[] original) {
        boolean callback = name.equals(EXECUTOR + "$2") || name.equals(EXECUTOR + "$SimulationThread");
        if (!callback && !name.equals(OPTIMIZER) && !name.equals(NLOPT)
                && !name.equals(NLOPT + "$1") && !name.equals(PEI_BATCH)) return null;
        ClassNode node = new ClassNode(ASM9);
        new ClassReader(original).accept(node, 0);
        int edits = 0;
        boolean evaluatedPointFallback = false;
        for (MethodNode method : node.methods) {
            if (name.equals(PEI_BATCH) && method.name.equals("doBatch")
                    && method.desc.equals("(Lcom/platformda/simulate/api/BatchRequest;Lcom/platformda/simulate/api/BatchResponse;)V")) {
                for (AbstractInsnNode instruction : method.instructions.toArray()) {
                    if (instruction instanceof MethodInsnNode) {
                        MethodInsnNode call = (MethodInsnNode) instruction;
                        if (call.name.equals("doBatch") && call.desc.equals("(Lcom/platformda/simulate/api/SimResponse;)V")) {
                            method.instructions.insertBefore(instruction, control("checkSimulation", "()V"));
                            edits++;
                        }
                    }
                }
            }
            if (callback && method.name.equals("isHalted") && method.desc.equals("()Z")) {
                method.instructions.clear();
                method.instructions.add(control("dispatchHalted", "()Z"));
                method.instructions.add(new InsnNode(IRETURN));
                edits++;
            }
            if (name.equals(OPTIMIZER) && method.name.equals("halt") && method.desc.equals("()V")) {
                method.instructions.insert(control("stop", "()V"));
                edits++;
            }
            if (name.equals(NLOPT) && method.name.equals("optimize")) {
                // 新版厂商已自行保存有效候选并处理空结果；不能再套旧版局部变量布局。
                for (AbstractInsnNode instruction : method.instructions.toArray()) {
                    if (instruction instanceof LdcInsnNode &&
                        "nlopt produced no valid evaluation, keep current result.".equals(((LdcInsnNode)instruction).cst)) {
                        evaluatedPointFallback = true;
                    }
                }
                method.instructions.insert(control("begin", "()V"));
                for (AbstractInsnNode instruction : method.instructions.toArray()) {
                    if (instruction instanceof LdcInsnNode && Double.valueOf(300).equals(((LdcInsnNode)instruction).cst)) {
                        method.instructions.set(instruction, control("remaining", "()D"));
                        edits++;
                    }
                }
                // 首个完整梯度尚未返回时列表为空；取消必须保留传入完整卡，避免厂商catch再次越界。
                for (TryCatchBlockNode block : method.tryCatchBlocks) {
                    if (!"java/lang/Exception".equals(block.type)) continue;
                    AbstractInsnNode store = block.handler.getNext();
                    while (store.getOpcode() < 0) store = store.getNext();
                    if (evaluatedPointFallback) {
                        if (!(store instanceof VarInsnNode) || store.getOpcode() != ASTORE || ((VarInsnNode)store).var != 21)
                            throw new IllegalStateException("Unsupported NLOPT evaluated-point exception layout");
                        continue;
                    }
                    if (!(store instanceof VarInsnNode) || store.getOpcode() != ASTORE || ((VarInsnNode)store).var != 19)
                        throw new IllegalStateException("Unsupported NLOPT exception layout");
                    InsnList guard = new InsnList();
                    LabelNode normal = new LabelNode();
                    guard.add(control("halted", "()Z"));
                    guard.add(new JumpInsnNode(IFEQ, normal));
                    guard.add(new VarInsnNode(ALOAD, 11));
                    guard.add(new MethodInsnNode(INVOKEINTERFACE, "java/util/List", "isEmpty", "()Z", true));
                    guard.add(new JumpInsnNode(IFEQ, normal));
                    LabelNode noLocal = new LabelNode();
                    guard.add(new VarInsnNode(ALOAD, 17));
                    guard.add(new JumpInsnNode(IFNULL, noLocal));
                    guard.add(new VarInsnNode(ALOAD, 17));
                    guard.add(new MethodInsnNode(INVOKEVIRTUAL, "nlopt/Opt", "delete", "()V", false));
                    guard.add(noLocal);
                    guard.add(new VarInsnNode(ALOAD, 16));
                    guard.add(new MethodInsnNode(INVOKEVIRTUAL, "nlopt/Opt", "delete", "()V", false));
                    guard.add(new VarInsnNode(ALOAD, 2));
                    guard.add(new VarInsnNode(ALOAD, 9));
                    guard.add(new InsnNode(ICONST_0));
                    guard.add(new InsnNode(AALOAD));
                    guard.add(new FieldInsnNode(PUTFIELD, "com/platformda/optimize/OptResult", "bestMem", "[D"));
                    guard.add(new VarInsnNode(ALOAD, 2));
                    guard.add(new InsnNode(ARETURN));
                    guard.add(normal);
                    method.instructions.insert(store, guard);
                    edits++;
                }
                for (AbstractInsnNode instruction : method.instructions.toArray()) {
                    if (instruction.getOpcode() == ARETURN) method.instructions.insertBefore(instruction, control("end", "()V"));
                }
            }
            if (name.equals(NLOPT + "$1") && method.name.equals("apply")) {
                // 前后边界均检查；不把取消后的部分数组交给数值梯度公式。
                method.instructions.insert(check());
                InsnList observation = new InsnList();
                observation.add(new VarInsnNode(ALOAD, 0));
                observation.add(new VarInsnNode(ALOAD, 1));
                observation.add(new VarInsnNode(ALOAD, 2));
                observation.add(control("observeNumerics", "(Ljava/lang/Object;[D[D)V"));
                method.instructions.insert(observation);
                for (AbstractInsnNode instruction : method.instructions.toArray()) {
                    if (instruction instanceof MethodInsnNode && ((MethodInsnNode)instruction).name.equals("getError")) {
                        method.instructions.insert(instruction, check());
                        edits++;
                    }
                }
            }
        }
        int expected = name.equals(NLOPT) ? (evaluatedPointFallback ? 1 : 3) : name.equals(NLOPT + "$1") ? 2 : 1;
        if (edits != expected) throw new IllegalStateException("Unsupported native stop API: " + name + "/" + edits);
        ClassWriter writer = new ClassWriter(ClassWriter.COMPUTE_FRAMES | ClassWriter.COMPUTE_MAXS) {
            @Override protected ClassLoader getClassLoader() { return loader; }
        };
        node.accept(writer);
        System.setProperty("gan.native.patch." + name.substring(name.lastIndexOf('/') + 1), "v1");
        return writer.toByteArray();
    }

    private static InsnList check() {
        InsnList code = new InsnList();
        LabelNode ready = new LabelNode();
        code.add(control("halted", "()Z"));
        code.add(new JumpInsnNode(IFEQ, ready));
        code.add(new TypeInsnNode(NEW, "nlopt/ForcedStopException"));
        code.add(new InsnNode(DUP));
        code.add(new LdcInsnNode("Cancelled incomplete objective/gradient"));
        code.add(new MethodInsnNode(INVOKESPECIAL, "nlopt/ForcedStopException", "<init>", "(Ljava/lang/String;)V", false));
        code.add(new InsnNode(ATHROW));
        code.add(ready);
        return code;
    }
}
