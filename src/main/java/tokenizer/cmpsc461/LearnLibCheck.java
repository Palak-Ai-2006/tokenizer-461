package tokenizer.cmpsc461;

import de.learnlib.algorithm.lstar.mealy.ExtensibleLStarMealyBuilder;
import de.learnlib.driver.simulator.MealySimulatorSUL;
import de.learnlib.filter.statistic.sul.ResetCounterSUL;
import de.learnlib.oracle.equivalence.MealyWMethodEQOracle;
import de.learnlib.oracle.membership.SULOracle;
import de.learnlib.util.Experiment.MealyExperiment;
import net.automatalib.alphabet.Alphabet;
import net.automatalib.alphabet.impl.Alphabets;
import net.automatalib.automaton.transducer.MealyMachine;
import net.automatalib.automaton.transducer.impl.CompactMealy;

public class LearnLibCheck {
    public static void main(String[] args) {
        // 1. Build a tiny target Mealy machine (a 2-state toggle)
        Alphabet<Character> alphabet = Alphabets.characters('a', 'b');
        CompactMealy<Character, String> target = new CompactMealy<>(alphabet);
        int s0 = target.addInitialState();
        int s1 = target.addState();
        target.addTransition(s0, 'a', s1, "TOGGLE_ON");
        target.addTransition(s0, 'b', s0, "STAY_OFF");
        target.addTransition(s1, 'a', s0, "TOGGLE_OFF");
        target.addTransition(s1, 'b', s1, "STAY_ON");

        // 2. Wrap it as a black-box System Under Learning (SUL)
        var sul = new ResetCounterSUL<>("MQ", new MealySimulatorSUL<>(target));
        var mqOracle = new SULOracle<>(sul);

        // 3. Configure L* learner & equivalence oracle
        var learner = new ExtensibleLStarMealyBuilder<Character, String>()
                .withAlphabet(alphabet)
                .withOracle(mqOracle)
                .create();
        var eqOracle = new MealyWMethodEQOracle<>(mqOracle, 2);

        // 4. Run active learning experiment
        var experiment = new MealyExperiment<>(learner, eqOracle, alphabet);
        MealyMachine<?, Character, ?, String> learned = experiment.run();

        System.out.println("Learned states: " + learned.size());
        System.out.println("Statistical data: " + sul.getStatisticalData().getSummary());
    }
}
